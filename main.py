#!/usr/bin/env python3
"""Train and evaluate CoR-GraNet on prepared multimodal brain-graph inputs."""

from __future__ import annotations

import argparse
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from dataset import (
    ABIDE_SITE_ORDER_PAPER,
    ABIDE_SITES,
    calibrate_per_roi_features,
    fold_tangent_center_and_scale,
    load_abide_cohorts,
    load_openneuro_cohort,
    prep_metadata_fold,
)
from metrics import (
    bootstrap_and_permutation_abide,
    bootstrap_and_permutation_openneuro,
    calc_fold_metrics,
    exact_paired_wilcoxon,
)
from model import build_cor_granet
from utils import (
    ALL_10_SEEDS,
    CONFIRM_SEEDS,
    DEV_SEEDS,
    build_raw_multimodal_features,
    evaluate_clinical_and_subtyping,
    evaluate_fold_interpretability,
    get_stratified_splits,
    load_configs,
    load_splits_table,
    minmax_scale,
    resolve_device,
    train_and_eval_fold,
)

PACKAGE_ROOT = Path(__file__).resolve().parent

ROI_DISPLAY_OPENNEURO = {
    "heschl_lh": "Heschl L",
    "heschl_rh": "Heschl R",
    "stg_lateral_lh": "STG L",
    "stg_lateral_rh": "STG R",
    "planum_temporale_lh": "Planum Temp L",
    "planum_temporale_rh": "Planum Temp R",
    "planum_polare_lh": "Planum Polar L",
    "planum_polare_rh": "Planum Polar R",
    "insula_short_lh": "Insula L",
    "insula_short_rh": "Insula R",
    "ifg_opercular_lh": "IFG Oper L",
    "ifg_opercular_rh": "IFG Oper R",
    "ifg_triangular_lh": "IFG Tri L",
    "ifg_triangular_rh": "IFG Tri R",
    "supramarginal_lh": "Supramarginal L",
    "supramarginal_rh": "Supramarginal R",
}

ABIDE_CLINICAL_COLS = [
    ("ADOS_TOTAL", "ASD_only"),
    ("ADOS_COMM", "ASD_only"),
    ("ADOS_SOCIAL", "ASD_only"),
    ("ADOS_STEREO_BEHAV", "ASD_only"),
    ("ADOS_GOTHAM_TOTAL", "ASD_only"),
    ("ADOS_GOTHAM_SEVERITY", "ASD_only"),
    ("ADI_R_SOCIAL_TOTAL_A", "ASD_only"),
    ("ADI_R_VERBAL_TOTAL_BV", "ASD_only"),
    ("ADI_RRB_TOTAL_C", "ASD_only"),
    ("SRS_RAW_TOTAL", "all_and_asd"),
    ("VINELAND_ABC_STANDARD", "all_and_asd"),
    ("VINELAND_COMMUNICATION_STANDARD", "all_and_asd"),
    ("VINELAND_SOCIAL_STANDARD", "all_and_asd"),
    ("VIQ", "all_and_asd"),
    ("PIQ", "all_and_asd"),
]

OPENNEURO_BEHAV_COLS = [
    ("win_mean_all", "all_and_asd"),
    ("win_stationary_mod0", "all_and_asd"),
    ("win_modulated_mod1", "all_and_asd"),
    ("win_low_snr_m9_m6", "all_and_asd"),
    ("win_high_snr_m3_0", "all_and_asd"),
    ("win_mod_benefit", "all_and_asd"),
]

MODALITY_SPECS = [
    ("complete_no_iq", "no_iq", "full", "none", "both"),
    ("imaging_only", "none", "full", "none", "both"),
    ("structural_only", "none", "structural_only", "none", "both"),
    ("functional_only", "none", "functional_only", "none", "both"),
    ("metadata_only", "no_iq", "metadata_only", "none", "both"),
    ("age_only", "age", "metadata_only", "none", "both"),
    ("sex_only", "sex", "metadata_only", "none", "abide"),
    ("hand_only", "hand", "metadata_only", "none", "both"),
    ("iq_only", "iq_only", "metadata_only", "none", "openneuro"),
    ("iq_only", "all_iq_only", "metadata_only", "none", "abide"),
    ("complete_with_iq", "full_iq", "full", "none", "both"),
    ("wo_decoupled_head_with_iq", "full_iq", "full", "wo_decoupled_head", "both"),
    ("wo_decoupled_head_no_iq", "no_iq", "full", "wo_decoupled_head", "both"),
]

ARCH_ABLATION_SPECS: list[tuple[str, dict]] = [
    ("full_no_iq", {}),
    ("wo_roi_readout", {"use_roi": False}),
    ("wo_spd_connectome", {"loco": "wo_spd"}),
    ("wo_lig", {"loco": "wo_lig"}),
    ("wo_granule_fusion", {"loco": "wo_granule_fusion"}),
    ("wo_cor_reuse", {"loco": "wo_cor_reuse"}),
    ("wo_global_mean_res", {"use_gmean": False}),
    ("wo_per_roi_zscore", {"cal": "global_pooling"}),
    ("wo_mult_interaction", {"loco": "wo_mult_interaction"}),
    ("wo_ridge_linear_head", {"use_lin": False, "ridge": 0.0}),
]

_SHARED_DATA: dict = {}


def _init_worker(shared_data: dict) -> None:
    torch.set_num_threads(1)
    _SHARED_DATA.update(shared_data)


def _execute_job(job: tuple) -> dict:
    suite, tag, cohort_idx, seed, opts = job
    on = _SHARED_DATA.get("on")
    ab = _SHARED_DATA.get("ab")
    src_sds = _SHARED_DATA.get("src_sds", {})
    dev_str = _SHARED_DATA.get("device", "cpu")
    arch_cfg = _SHARED_DATA.get("arch_cfg", {})
    opt_cfg = _SHARED_DATA.get("opt_cfg", {})
    splits_table = _SHARED_DATA.get("splits_table")
    abide_sites = _SHARED_DATA.get("abide_sites", ABIDE_SITES)
    outer_folds = int(_SHARED_DATA.get("outer_folds", 5))

    with threadpool_limits(limits=1):
        if suite in ("main", "mod", "ksweep", "loco"):
            meta_m = opts.get("meta_m", "no_iq")
            abl_m = opts.get("abl_m", "full")
            loco = opts.get("loco", "none")
            k_val = opts.get("k_val")
            cal = opts.get("cal", "zscore")
            u_roi = opts.get("use_roi", True)
            u_tan = opts.get("use_tan", True)
            u_sig = opts.get("use_signed", True)
            u_lin = opts.get("use_lin", True)
            u_gm = opts.get("use_gmean", True)
            rlam = opts.get("ridge")
            aux_w = opts.get("aux")
            u_swa = opts.get("swa", True)
            keep_oof = opts.get("keep_oof", False)

            if cohort_idx == -1:
                assert on is not None
                y = on["labels"]
                splits = get_stratified_splits(
                    y, seed, site_index=None, splits_table=splits_table, site_name=None, n_splits=outer_folds
                )
                fr, diags = [], []
                oof = np.zeros(len(y), dtype=np.float64)
                for fold, (tr, te) in enumerate(splits):
                    trs, tes = calibrate_per_roi_features(on["s_nodes"][tr], on["s_nodes"][te], mode=cal)
                    trf, tef = calibrate_per_roi_features(on["f_nodes"][tr], on["f_nodes"][te], mode=cal)
                    trt, tet = fold_tangent_center_and_scale(on["log_spd"], tr, te)
                    trm, tem = prep_metadata_fold(on["meta"], tr, te, "openneuro", meta_m)
                    fseed = 72 + seed * 100 + fold
                    model = build_cor_granet(
                        trs, trf, trt, trm, "openneuro", fseed,
                        ablation_mode=abl_m, n_granules=k_val, loco=loco,
                        use_roi_readout=u_roi, use_tangent_branch=u_tan, use_signed_adj=u_sig,
                        use_linear_reuse_head=u_lin, use_global_mean_res=u_gm, arch_cfg=arch_cfg,
                    )
                    padj = None
                    if u_sig:
                        ap_all, an_all = (on["eye_ap"], on["eye_an"]) if abl_m == "structural_only" else (on["ap"], on["an"])
                        padj = (ap_all[tr], an_all[tr], ap_all[te], an_all[te])
                    p, dg = train_and_eval_fold(
                        model, trs, trf, on["adj"][tr], trt, trm, y[tr], tes, tef, on["adj"][te], tet, tem,
                        seed=fseed, ridge_lambda=rlam, aux_weight=aux_w, use_swa=u_swa,
                        precomputed_adj=padj, device=dev_str, arch_cfg=arch_cfg, opt_cfg=opt_cfg,
                    )
                    oof[te] = p
                    fr.append(calc_fold_metrics(y[te], (p >= 0.5).astype(int), p))
                    diags.append(dg)
                return {
                    "suite": suite, "tag": tag, "kind": "openneuro", "site": "openneuro",
                    "N": int(len(y)), "ASD": int(y.sum()), "TD": int(len(y) - y.sum()), "seed": seed,
                    **{m: float(np.mean([r[m] for r in fr])) for m in ["BA", "Macro_F1", "MCC", "AUC"]},
                    "oof": oof if keep_oof else None,
                }

            assert ab is not None
            si = cohort_idx
            site = abide_sites[si]
            canon_si = ABIDE_SITES.index(site) if site in ABIDE_SITES else si
            sd = ab[site]
            ys = sd["labels"]
            splits = get_stratified_splits(
                ys, seed, site_index=canon_si, splits_table=splits_table, site_name=site, n_splits=outer_folds
            )
            fr, diags = [], []
            oof = np.zeros(len(ys), dtype=np.float64)
            for fold, (tr, te) in enumerate(splits):
                trs, tes = calibrate_per_roi_features(sd["s_nodes"][tr], sd["s_nodes"][te], mode=cal)
                trf, tef = calibrate_per_roi_features(sd["f_nodes"][tr], sd["f_nodes"][te], mode=cal)
                trt, tet = fold_tangent_center_and_scale(sd["log_spd"], tr, te)
                trm, tem = prep_metadata_fold(sd["meta"], tr, te, "abide", meta_m)
                fseed = 72 + seed * 1000 + canon_si * 20 + fold
                model = build_cor_granet(
                    trs, trf, trt, trm, "abide", fseed,
                    ablation_mode=abl_m, n_granules=k_val, loco=loco,
                    use_roi_readout=u_roi, use_tangent_branch=u_tan, use_signed_adj=u_sig,
                    use_linear_reuse_head=u_lin, use_global_mean_res=u_gm, arch_cfg=arch_cfg,
                )
                padj = None
                if u_sig:
                    ap_all, an_all = (sd["eye_ap"], sd["eye_an"]) if abl_m == "structural_only" else (sd["ap"], sd["an"])
                    padj = (ap_all[tr], an_all[tr], ap_all[te], an_all[te])
                p, dg = train_and_eval_fold(
                    model, trs, trf, sd["adj"][tr], trt, trm, ys[tr], tes, tef, sd["adj"][te], tet, tem,
                    seed=fseed, ridge_lambda=rlam, aux_weight=aux_w, use_swa=u_swa,
                    precomputed_adj=padj, device=dev_str, arch_cfg=arch_cfg, opt_cfg=opt_cfg,
                )
                oof[te] = p
                fr.append(calc_fold_metrics(ys[te], (p >= 0.5).astype(int), p))
                diags.append(dg)
            return {
                "suite": suite, "tag": tag, "kind": "abide_site", "site": site,
                "N": int(len(ys)), "ASD": int(ys.sum()), "TD": int(len(ys) - ys.sum()), "seed": seed,
                **{m: float(np.mean([r[m] for r in fr])) for m in ["BA", "Macro_F1", "MCC", "AUC"]},
                "oof": oof if keep_oof else None,
            }

        if suite == "transfer":
            assert ab is not None
            transfer_mode = tag
            src_sd = src_sds[seed]
            latent_prefixes = (
                "func_scale_fusion.", "lig_encoder.", "granule_fusion.", "classifier.",
                "aux_", "bilin_joint.", "meta_head.", "modal_logit_gate",
            )
            si = cohort_idx
            site = abide_sites[si]
            canon_si = ABIDE_SITES.index(site) if site in ABIDE_SITES else si
            sd = ab[site]
            ys = sd["labels"]
            splits = get_stratified_splits(
                ys, seed, site_index=canon_si, splits_table=splits_table, site_name=site, n_splits=outer_folds
            )
            fr = []
            loaded_t = loaded_p = tot_p = 0
            for fold, (tr, te) in enumerate(splits):
                trs2, tes2 = calibrate_per_roi_features(sd["s_nodes"][tr], sd["s_nodes"][te], mode="zscore")
                trf2, tef2 = calibrate_per_roi_features(sd["f_nodes"][tr], sd["f_nodes"][te], mode="zscore")
                trt2, tet2 = fold_tangent_center_and_scale(sd["log_spd"], tr, te)
                trm2, tem2 = prep_metadata_fold(sd["meta"], tr, te, "abide", "no_iq")
                fseed = 72 + seed * 1000 + canon_si * 20 + fold
                tgt_model = build_cor_granet(
                    trs2, trf2, trt2, trm2, "abide", fseed, ablation_mode="full", arch_cfg=arch_cfg
                )
                tgt_sd = tgt_model.state_dict()
                lt = lp = 0
                tp = sum(v.numel() for v in tgt_sd.values())
                for k, v in tgt_sd.items():
                    if k == "func_scale_fusion.global_logit":
                        continue
                    if k not in src_sd or src_sd[k].shape != v.shape:
                        continue
                    if transfer_mode == "latent_fusion" and not k.startswith(latent_prefixes):
                        continue
                    tgt_sd[k] = src_sd[k].clone()
                    lt += 1
                    lp += v.numel()
                tgt_model.load_state_dict(tgt_sd)
                loaded_t, loaded_p, tot_p = lt, lp, tp
                padj = (sd["ap"][tr], sd["an"][tr], sd["ap"][te], sd["an"][te])
                p, _ = train_and_eval_fold(
                    tgt_model, trs2, trf2, sd["adj"][tr], trt2, trm2, ys[tr], tes2, tef2, sd["adj"][te], tet2, tem2,
                    seed=fseed, precomputed_adj=padj, device=dev_str, arch_cfg=arch_cfg, opt_cfg=opt_cfg,
                )
                fr.append(calc_fold_metrics(ys[te], (p >= 0.5).astype(int), p))
            return {
                "suite": "transfer", "tag": transfer_mode, "kind": "abide_site", "site": site,
                "N": int(len(ys)), "seed": seed, "loaded_tensors": loaded_t,
                "loaded_params": loaded_p, "total_params": tot_p,
                **{m: float(np.mean([r[m] for r in fr])) for m in ["BA", "Macro_F1", "MCC", "AUC"]},
            }

        if suite == "interp":
            fold = int(opts["fold"])
            run_pert = bool(opts.get("run_perturbations", True))
            if cohort_idx == -1:
                assert on is not None
                ds_key, site, d = "openneuro", "openneuro", on
                y = d["labels"]
                tr, te = get_stratified_splits(
                    y, seed, site_index=None, splits_table=splits_table, site_name=None, n_splits=outer_folds
                )[fold]
                fseed = 72 + seed * 100 + fold
                rng = np.random.default_rng(50000 + seed * 10 + fold)
            else:
                assert ab is not None
                ds_key, site = "abide", abide_sites[cohort_idx]
                canon_si = ABIDE_SITES.index(site) if site in ABIDE_SITES else cohort_idx
                d = ab[site]
                y = d["labels"]
                tr, te = get_stratified_splits(
                    y, seed, site_index=canon_si, splits_table=splits_table, site_name=site, n_splits=outer_folds
                )[fold]
                fseed = 72 + seed * 1000 + canon_si * 20 + fold
                rng = np.random.default_rng(50000 + (canon_si + 1) * 500 + seed * 10 + fold)

            trs, tes = calibrate_per_roi_features(d["s_nodes"][tr], d["s_nodes"][te], mode="zscore")
            trf, tef = calibrate_per_roi_features(d["f_nodes"][tr], d["f_nodes"][te], mode="zscore")
            trt, tet = fold_tangent_center_and_scale(d["log_spd"], tr, te)
            trm, tem = prep_metadata_fold(d["meta"], tr, te, ds_key, "no_iq")
            model = build_cor_granet(trs, trf, trt, trm, ds_key, fseed, ablation_mode="full", arch_cfg=arch_cfg)
            padj = (d["ap"][tr], d["an"][tr], d["ap"][te], d["an"][te])
            train_and_eval_fold(
                model, trs, trf, d["adj"][tr], trt, trm, y[tr], tes, tef, d["adj"][te], tet, tem,
                seed=fseed, precomputed_adj=padj, device=dev_str, arch_cfg=arch_cfg, opt_cfg=opt_cfg,
            )
            res = evaluate_fold_interpretability(
                model, trs, tes, tef, trm, tem, y[tr], d["ap"][te], d["an"][te], tet, te, rng,
                run_perturbations=run_pert, device=dev_str, arch_cfg=arch_cfg,
            )
            return {"suite": "interp", "cohort_idx": cohort_idx, "site": site, "seed": seed, "fold": fold, **res}

        raise ValueError(f"Unknown suite: {suite}")


def _aggregate_seed_records(records: list[dict], key_col: str) -> pd.DataFrame:
    df_r = pd.DataFrame(records)
    rows = []
    for _, r in df_r[df_r["kind"] == "openneuro"].iterrows():
        rows.append(
            {
                "dataset": "openneuro", key_col: r["tag"], "seed": int(r["seed"]),
                "BA": float(r["BA"]), "Macro_F1": float(r["Macro_F1"]), "MCC": float(r["MCC"]), "AUC": float(r["AUC"]),
            }
        )
    ab_part = df_r[df_r["kind"] == "abide_site"]
    if len(ab_part) > 0:
        for (tag, sd), g in ab_part.groupby(["tag", "seed"]):
            w = g["N"].to_numpy(dtype=np.float64)
            rows.append(
                {
                    "dataset": "abide_sitewise", key_col: tag, "seed": int(sd),
                    "BA": float(np.average(g["BA"], weights=w)),
                    "Macro_F1": float(np.average(g["Macro_F1"], weights=w)),
                    "MCC": float(np.average(g["MCC"], weights=w)),
                    "AUC": float(np.average(g["AUC"], weights=w)),
                }
            )
    return pd.DataFrame(rows).sort_values(["dataset", key_col, "seed"]).reset_index(drop=True)


def connectivity_edges_table9(
    dataset: str, adjacency: np.ndarray, labels: np.ndarray, roi_names: list[str]
) -> pd.DataFrame:
    """Rank unique connections by absolute ASD-minus-TD Cohen's d (Table 9)."""
    i, j = np.triu_indices(len(roi_names), k=1)
    edges = adjacency[:, i, j]
    asd, td = edges[labels == 1], edges[labels == 0]
    if min(len(asd), len(td)) < 2:
        raise ValueError(f"{dataset}: Table 9 needs at least two subjects per group.")

    pooled_var = (
        (len(asd) - 1) * asd.var(axis=0, ddof=1, dtype=np.float64)
        + (len(td) - 1) * td.var(axis=0, ddof=1, dtype=np.float64)
    ) / (len(asd) + len(td) - 2)
    difference = asd.mean(axis=0, dtype=np.float64) - td.mean(axis=0, dtype=np.float64)
    d = np.divide(difference, np.sqrt(pooled_var), out=np.full_like(difference, np.nan), where=pooled_var > 0)
    valid = np.flatnonzero(np.isfinite(d))
    top = valid[np.argsort(-np.abs(d[valid]), kind="stable")[:8]]
    names = np.asarray(roi_names)
    return pd.DataFrame({
        "dataset": dataset, "rank": np.arange(1, len(top) + 1),
        "roi_i_id": i[top] + 1, "roi_j_id": j[top] + 1,
        "roi_i": names[i[top]], "roi_j": names[j[top]],
        "cohens_d": d[top], "abs_cohens_d": np.abs(d[top]),
    })


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configs", type=Path, default=PACKAGE_ROOT / "configs.json", help="Path to configs.json.")
    parser.add_argument(
        "--dataset",
        choices=["openneuro", "abide", "all"],
        default="openneuro",
        help="Target dataset(s): 'openneuro', 'abide', or 'all'.",
    )
    parser.add_argument(
        "--mode",
        choices=["main", "modality_ablation", "k_sweep", "arch_ablation", "transfer", "saliency", "faithfulness"],
        default="main",
        help="CoR-GraNet evaluation mode.",
    )
    parser.add_argument("--openneuro-data", type=Path, default=None, help="Override OpenNeuro NPZ path from configs.json.")
    parser.add_argument("--abide-data", type=Path, default=None, help="Override ABIDE NPZ path from configs.json.")
    parser.add_argument("--splits-file", type=Path, default=None, help="Override splits_10seeds.json path from configs.json.")
    parser.add_argument(
        "--device",
        choices=["cpu", "cuda", "mps", "auto"],
        default="cpu",
        help="Execution device: 'cpu' (default, exact paper reproduction), 'cuda', 'mps' (Apple Silicon), or 'auto'.",
    )
    parser.add_argument("--output-dir", type=Path, default=PACKAGE_ROOT / "results")
    parser.add_argument("--workers", type=int, default=max(1, min(os.cpu_count() or 4, 18)))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raw_cfg = load_configs(args.configs)
    paper_cfg = raw_cfg.get("paper_configuration", raw_cfg)
    eval_cfg = paper_cfg.get("evaluation_protocol", {})
    arch_cfg = paper_cfg.get("architecture", {})
    opt_cfg = paper_cfg.get("optimization", {})
    ds_cfg = paper_cfg.get("datasets", {})

    dev_seeds = [int(s) for s in eval_cfg.get("development_seeds", DEV_SEEDS)]
    confirm_seeds = [int(s) for s in eval_cfg.get("confirmation_seeds", CONFIRM_SEEDS)]
    all_seeds = [int(s) for s in eval_cfg.get("all_10_seeds", ALL_10_SEEDS)]
    outer_folds = int(eval_cfg.get("outer_cv_folds", 5))
    abide_sites = list(eval_cfg.get("abide_sites", ABIDE_SITES))
    abide_paper_order = list(eval_cfg.get("abide_paper_display_order", ABIDE_SITE_ORDER_PAPER))

    openneuro_path = args.openneuro_data or (
        PACKAGE_ROOT / ds_cfg.get("openneuro", {}).get("npz_path", "data/openneuro.npz")
    )
    abide_path = args.abide_data or (
        PACKAGE_ROOT / ds_cfg.get("abide", {}).get("npz_path", "data/abide.npz")
    )
    splits_path = args.splits_file or (PACKAGE_ROOT / ds_cfg.get("splits_path", "data/splits_10seeds.json"))
    splits_table = load_splits_table(splits_path)
    spd_min_eig = float(arch_cfg.get("spd_target_min_eig", 0.25))

    resolved_dev = resolve_device(args.device)
    dev_str = str(resolved_dev)
    eff_workers = args.workers if resolved_dev.type == "cpu" else 1
    args.output_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    torch.set_num_threads(1)

    run_on = args.dataset in ("openneuro", "all") or args.mode == "transfer"
    run_ab = args.dataset in ("abide", "all") or args.mode == "transfer"

    shared: dict = {
        "on": None,
        "ab": None,
        "src_sds": {},
        "device": dev_str,
        "arch_cfg": arch_cfg,
        "opt_cfg": opt_cfg,
        "splits_table": splits_table,
        "abide_sites": abide_sites,
        "outer_folds": outer_folds,
    }
    if run_on:
        shared["on"] = load_openneuro_cohort(openneuro_path, spd_target_min_eig=spd_min_eig)
    if run_ab:
        shared["ab"] = load_abide_cohorts(abide_path, sites=abide_sites, spd_target_min_eig=spd_min_eig)

    if args.mode == "transfer":
        on = shared["on"]
        y_on = on["labels"]
        idx_all = np.arange(len(y_on))
        trs_f, _ = calibrate_per_roi_features(on["s_nodes"], on["s_nodes"], mode="zscore")
        trf_f, _ = calibrate_per_roi_features(on["f_nodes"], on["f_nodes"], mode="zscore")
        trt_f, _ = fold_tangent_center_and_scale(on["log_spd"], idx_all, idx_all)
        trm_f, _ = prep_metadata_fold(on["meta"], idx_all, idx_all, "openneuro", "no_iq")
        for sd in all_seeds:
            sseed = 72 + sd * 100
            m = build_cor_granet(trs_f, trf_f, trt_f, trm_f, "openneuro", sseed, ablation_mode="full", arch_cfg=arch_cfg)
            train_and_eval_fold(
                m, trs_f, trf_f, on["adj"], trt_f, trm_f, y_on, trs_f, trf_f, on["adj"], trt_f, trm_f,
                seed=sseed, device=dev_str, arch_cfg=arch_cfg, opt_cfg=opt_cfg,
            )
            shared["src_sds"][sd] = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}

    cohorts_active = []
    if args.dataset in ("openneuro", "all"):
        cohorts_active.append(-1)
    if (args.dataset in ("abide", "all") or args.mode == "transfer") and run_ab:
        cohorts_active.extend(range(len(abide_sites)))

    jobs = []
    if args.mode == "main":
        for setting, meta_m, abl_m in [("complete_no_iq", "no_iq", "full"), ("imaging_only", "none", "full")]:
            for sd in all_seeds:
                for ci in cohorts_active:
                    jobs.append(("main", setting, ci, sd, {"meta_m": meta_m, "abl_m": abl_m, "keep_oof": setting == "complete_no_iq"}))
    elif args.mode == "modality_ablation":
        for setting, meta_m, abl_m, loco, scope in MODALITY_SPECS:
            for sd in all_seeds:
                for ci in cohorts_active:
                    if (scope == "openneuro" and ci != -1) or (scope == "abide" and ci == -1):
                        continue
                    jobs.append(("mod", setting, ci, sd, {"meta_m": meta_m, "abl_m": abl_m, "loco": loco, "keep_oof": setting == "complete_no_iq"}))
    elif args.mode == "k_sweep":
        for kv in range(1, 11):
            for sd in all_seeds:
                for ci in cohorts_active:
                    jobs.append(("ksweep", kv, ci, sd, {"k_val": kv}))
    elif args.mode == "arch_ablation":
        for vname, opt in ARCH_ABLATION_SPECS:
            for sd in all_seeds:
                for ci in cohorts_active:
                    jobs.append(("loco", vname, ci, sd, opt))
    elif args.mode == "transfer":
        for tm in ["latent_fusion", "all_compatible"]:
            for sd in all_seeds:
                for ci in range(len(abide_sites)):
                    jobs.append(("transfer", tm, ci, sd, {}))
    elif args.mode in ("saliency", "faithfulness"):
        run_pert = args.mode == "faithfulness"
        for ci in cohorts_active:
            for sd in all_seeds:
                for fold in range(outer_folds):
                    jobs.append(("interp", args.mode, ci, sd, {"fold": fold, "run_perturbations": run_pert}))

    print(f"[CoR-GraNet] Running {len(jobs)} jobs on device={dev_str} (workers={eff_workers})...", flush=True)
    results = []
    if eff_workers == 1:
        _init_worker(shared)
        for j in jobs:
            results.append(_execute_job(j))
    else:
        with ProcessPoolExecutor(max_workers=eff_workers, initializer=_init_worker, initargs=(shared,)) as ex:
            futs = [ex.submit(_execute_job, j) for j in jobs]
            for fut in as_completed(futs):
                results.append(fut.result())

    # Summarize according to mode
    main_recs = [r for r in results if r["suite"] in ("main", "mod")]
    if main_recs:
        df_m = _aggregate_seed_records(main_recs, "setting")
        df_m.to_csv(args.output_dir / "cor_granet_per_seed.csv", index=False)
        print("\n=== CoR-GraNet Ten-Split Summary (Mean ± SD across 10 Stratified 5-Fold Splits) ===")
        for ds in df_m["dataset"].unique():
            for stg in df_m[df_m["dataset"] == ds]["setting"].unique():
                sub = df_m[(df_m["dataset"] == ds) & (df_m["setting"] == stg)].sort_values("seed")
                dev_ba = float(sub[sub["seed"].isin(dev_seeds)]["BA"].mean())
                conf_ba = float(sub[sub["seed"].isin(confirm_seeds)]["BA"].mean())
                print(
                    f"  {ds:15s} | {stg:25s} | BA {sub['BA'].mean():.3f}±{sub['BA'].std(ddof=1):.3f} "
                    f"(Dev {dev_ba:.3f} / Confirm {conf_ba:.3f}) | "
                    f"MCC {sub['MCC'].mean():.3f}±{sub['MCC'].std(ddof=1):.3f} | "
                    f"AUC {sub['AUC'].mean():.3f}±{sub['AUC'].std(ddof=1):.3f}"
                )

        stat_rows = []
        on_oof = [r for r in main_recs if r["kind"] == "openneuro" and r["tag"] == "complete_no_iq" and r["oof"] is not None]
        if len(on_oof) == len(all_seeds):
            on_mat = np.stack([r["oof"] for r in sorted(on_oof, key=lambda x: x["seed"])], axis=0)
            bp_on = bootstrap_and_permutation_openneuro(shared["on"]["labels"], on_mat, n_rep=5000)
            sub_on = df_m[(df_m["dataset"] == "openneuro") & (df_m["setting"] == "complete_no_iq")]
            bp_on.update(
                {
                    "dev_BA": float(sub_on[sub_on["seed"].isin(dev_seeds)]["BA"].mean()),
                    "confirm_BA": float(sub_on[sub_on["seed"].isin(confirm_seeds)]["BA"].mean()),
                    "BA_mean": float(sub_on["BA"].mean()),
                    "MCC_mean": float(sub_on["MCC"].mean()),
                    "AUC_mean": float(sub_on["AUC"].mean()),
                }
            )
            stat_rows.append(bp_on)

        ab_oof = [r for r in main_recs if r["kind"] == "abide_site" and r["tag"] == "complete_no_iq" and r["oof"] is not None]
        if len(ab_oof) == len(abide_sites) * len(all_seeds):
            ab_mats = {
                s: np.stack([r["oof"] for r in sorted([x for x in ab_oof if x["site"] == s], key=lambda x: x["seed"])], axis=0)
                for s in abide_sites
            }
            bp_ab = bootstrap_and_permutation_abide({s: shared["ab"][s]["labels"] for s in abide_sites}, ab_mats, abide_sites, n_rep=5000)
            sub_ab = df_m[(df_m["dataset"] == "abide_sitewise") & (df_m["setting"] == "complete_no_iq")]
            bp_ab.update(
                {
                    "dev_BA": float(sub_ab[sub_ab["seed"].isin(dev_seeds)]["BA"].mean()),
                    "confirm_BA": float(sub_ab[sub_ab["seed"].isin(confirm_seeds)]["BA"].mean()),
                    "BA_mean": float(sub_ab["BA"].mean()),
                    "MCC_mean": float(sub_ab["MCC"].mean()),
                    "AUC_mean": float(sub_ab["AUC"].mean()),
                }
            )
            stat_rows.append(bp_ab)
            df_ps = pd.DataFrame(ab_oof).drop(columns=["oof"])
            ordered_sites = [s for s in abide_paper_order if s in set(abide_sites)]
            site_rows = [
                {
                    "Site": site,
                    "N": int(df_ps[df_ps["site"] == site]["N"].iloc[0]),
                    "ASD": int(df_ps[df_ps["site"] == site]["ASD"].iloc[0]),
                    "TD": int(df_ps[df_ps["site"] == site]["TD"].iloc[0]),
                    "BA_mean": float(df_ps[df_ps["site"] == site]["BA"].mean()),
                    "BA_sd": float(df_ps[df_ps["site"] == site]["BA"].std(ddof=1)),
                    "MCC_mean": float(df_ps[df_ps["site"] == site]["MCC"].mean()),
                    "MCC_sd": float(df_ps[df_ps["site"] == site]["MCC"].std(ddof=1)),
                    "AUC_mean": float(df_ps[df_ps["site"] == site]["AUC"].mean()),
                    "AUC_sd": float(df_ps[df_ps["site"] == site]["AUC"].std(ddof=1)),
                }
                for site in ordered_sites
            ]
            pd.DataFrame(site_rows).to_csv(args.output_dir / "abide_per_site_summary.csv", index=False)

            thr_rows = []
            for thr in (20, 30, 40, 50):
                retained = [r for r in site_rows if r["N"] >= thr]
                if not retained:
                    continue
                w = np.array([r["N"] for r in retained], dtype=np.float64)
                w /= w.sum()
                row_t: dict[str, object] = {
                    "threshold": f"N>={thr}",
                    "n_sites": len(retained),
                    "retained_sites": ", ".join(r["Site"] for r in retained),
                    "n_subjects": int(sum(r["N"] for r in retained)),
                    "n_asd": int(sum(r["ASD"] for r in retained)),
                    "n_td": int(sum(r["TD"] for r in retained)),
                }
                for m_col, out_prefix in [("BA_mean", "BA"), ("MCC_mean", "MCC"), ("AUC_mean", "AUC")]:
                    vals = np.array([r[m_col] for r in retained], dtype=np.float64)
                    m_bar = float(np.sum(w * vals))
                    sigma_w = float(np.sqrt(np.sum(w * (vals - m_bar) ** 2))) if len(retained) > 1 else np.nan
                    row_t[f"{out_prefix}_weighted_mean"] = m_bar
                    row_t[f"{out_prefix}_sigma_w"] = sigma_w
                thr_rows.append(row_t)
            pd.DataFrame(thr_rows).to_csv(args.output_dir / "abide_site_threshold_table4.csv", index=False)

        if stat_rows:
            pd.DataFrame(stat_rows).to_csv(args.output_dir / "statistical_validation_table3.csv", index=False)

    k_recs = [r for r in results if r["suite"] == "ksweep"]
    if k_recs:
        _aggregate_seed_records(k_recs, "K").to_csv(args.output_dir / "k_sweep_per_seed.csv", index=False)

    loco_recs = [r for r in results if r["suite"] == "loco"]
    if loco_recs:
        df_l = _aggregate_seed_records(loco_recs, "variant")
        df_l.to_csv(args.output_dir / "arch_ablation_per_seed.csv", index=False)
        print("\n=== Architectural Ablation Summary (Table 7) ===")
        for ds in df_l["dataset"].unique():
            ref = df_l[(df_l["dataset"] == ds) & (df_l["variant"] == "full_no_iq")].sort_values("seed")
            for vname, _ in ARCH_ABLATION_SPECS:
                sub = df_l[(df_l["dataset"] == ds) & (df_l["variant"] == vname)].sort_values("seed")
                p_ba = exact_paired_wilcoxon(ref["BA"].values - sub["BA"].values) if vname != "full_no_iq" else 1.0
                print(
                    f"  {ds:15s} | {vname:22s} | BA {sub['BA'].mean():.3f}±{sub['BA'].std(ddof=1):.3f} (p={p_ba:.4f}) | "
                    f"MCC {sub['MCC'].mean():.3f}±{sub['MCC'].std(ddof=1):.3f} | "
                    f"AUC {sub['AUC'].mean():.3f}±{sub['AUC'].std(ddof=1):.3f}"
                )

    tr_recs = [r for r in results if r["suite"] == "transfer"]
    if tr_recs:
        df_tr_site = pd.DataFrame(tr_recs)
        tr_rows = [
            {
                "transfer_mode": tm,
                "seed": int(sd),
                "loaded_tensors": int(g["loaded_tensors"].iloc[0]),
                "loaded_params": int(g["loaded_params"].iloc[0]),
                "total_params": int(g["total_params"].iloc[0]),
                "BA": float(np.average(g["BA"], weights=g["N"].to_numpy(dtype=np.float64))),
                "MCC": float(np.average(g["MCC"], weights=g["N"].to_numpy(dtype=np.float64))),
                "AUC": float(np.average(g["AUC"], weights=g["N"].to_numpy(dtype=np.float64))),
            }
            for (tm, sd), g in df_tr_site.groupby(["tag", "seed"])
        ]
        pd.DataFrame(tr_rows).sort_values(["transfer_mode", "seed"]).to_csv(
            args.output_dir / "partial_transfer_per_seed.csv", index=False
        )

    interp_recs = [r for r in results if r["suite"] == "interp"]
    if interp_recs:
        edge_tables = []
        if -1 in cohorts_active:
            on = shared["on"]
            display_names = [ROI_DISPLAY_OPENNEURO.get(n, n) for n in on["roi_names"]]
            edge_tables.append(connectivity_edges_table9("openneuro", on["adj"], on["labels"], display_names))
            on_res = [r for r in interp_recs if r["cohort_idx"] == -1]
            s_sum, f_sum, as_sum, af_sum, top5 = np.zeros(16), np.zeros(16), np.zeros(16), np.zeros(16), np.zeros(16)
            n_tot = 0
            for r in on_res:
                s_sum += r["s_grad"].sum(axis=0)
                f_sum += r["f_grad"].sum(axis=0)
                as_sum += r["att_s"].sum(axis=0)
                af_sum += r["att_f"].sum(axis=0)
                n_tot += len(r["te_idx"])
                psi = 0.25 * (
                    minmax_scale(r["s_grad"].mean(axis=0))
                    + minmax_scale(r["f_grad"].mean(axis=0))
                    + minmax_scale(r["att_s"].mean(axis=0))
                    + minmax_scale(r["att_f"].mean(axis=0))
                )
                top5[np.argsort(-psi)[:5]] += 1.0
            s_n, f_n, as_n, af_n = minmax_scale(s_sum / n_tot), minmax_scale(f_sum / n_tot), minmax_scale(as_sum / n_tot), minmax_scale(af_sum / n_tot)
            i_on = 0.25 * (s_n + f_n + as_n + af_n)
            f_on = top5 / len(on_res)
            t_on = 0.5 * f_on + 0.5 * minmax_scale(i_on)
            c_on = 0.5 * minmax_scale(i_on) + 0.5 * minmax_scale(t_on)
            df_on_sal = pd.DataFrame(
                {
                    "roi": shared["on"]["roi_names"],
                    "display_roi": display_names,
                    "I_r": i_on, "S_s_norm": s_n, "alpha_s_norm": as_n, "S_f_norm": f_n, "alpha_f_norm": af_n,
                    "F_r": f_on, "T_r": t_on, "C_r": c_on,
                }
            ).sort_values("I_r", ascending=False)
            df_on_sal.to_csv(args.output_dir / "openneuro_roi_saliency_table8.csv", index=False)

        if 0 in cohorts_active:
            ab_res = [r for r in interp_recs if r["cohort_idx"] >= 0]
            ab_s, ab_f, ab_as, ab_af, top10 = np.zeros(128), np.zeros(128), np.zeros(128), np.zeros(128), np.zeros(128)
            ab_n = 0
            for r in ab_res:
                ab_s += r["s_grad"].sum(axis=0)
                ab_f += r["f_grad"].sum(axis=0)
                ab_as += r["att_s"].sum(axis=0)
                ab_af += r["att_f"].sum(axis=0)
                ab_n += len(r["te_idx"])
                psi = 0.25 * (
                    minmax_scale(r["s_grad"].mean(axis=0))
                    + minmax_scale(r["f_grad"].mean(axis=0))
                    + minmax_scale(r["att_s"].mean(axis=0))
                    + minmax_scale(r["att_f"].mean(axis=0))
                )
                top10[np.argsort(-psi)[:10]] += 1.0
            ab_sn, ab_fn, ab_asn, ab_afn = minmax_scale(ab_s / ab_n), minmax_scale(ab_f / ab_n), minmax_scale(ab_as / ab_n), minmax_scale(ab_af / ab_n)
            i_ab = 0.25 * (ab_sn + ab_fn + ab_asn + ab_afn)
            f_ab = top10 / len(ab_res)
            t_ab = 0.5 * f_ab + 0.5 * minmax_scale(i_ab)
            c_ab = 0.5 * minmax_scale(i_ab) + 0.5 * minmax_scale(t_ab)
            ab_archive = np.load(abide_path, allow_pickle=False)
            labels = (
                [str(x) for x in ab_archive["roi_names"]]
                if "roi_names" in ab_archive
                else [f"DiFuMo_{i:03d}" for i in range(1, 129)]
            )
            pd.DataFrame(
                {"node_id": np.arange(1, 129), "display_label": labels, "I_r": i_ab, "F_r": f_ab, "T_r": t_ab, "C_r": c_ab}
            ).sort_values("C_r", ascending=False).to_csv(args.output_dir / "abide_roi_contribution_table10.csv", index=False)
            sites = [shared["ab"][site] for site in abide_sites]
            edge_tables.append(connectivity_edges_table9(
                "abide", np.concatenate([site["adj"] for site in sites]),
                np.concatenate([site["labels"] for site in sites]), labels,
            ))

        pd.concat(edge_tables, ignore_index=True).to_csv(args.output_dir / "connectivity_edges_table9.csv", index=False)

        if args.mode == "faithfulness":
            faith_rows = []
            for ds_name in ([d for d in ("openneuro", "abide_sitewise") if (d == "openneuro" and -1 in cohorts_active) or (d == "abide_sitewise" and 0 in cohorts_active)]):
                for seed in all_seeds:
                    sub_res = [
                        r for r in interp_recs
                        if r["seed"] == seed and ((r["cohort_idx"] == -1) if ds_name == "openneuro" else (r["cohort_idx"] >= 0))
                    ]
                    for kind, frac in [
                        ("roi_deletion", 0.20), ("roi_deletion", 0.40), ("roi_deletion", 0.50),
                        ("edge_deletion", 0.20), ("edge_deletion", 0.40), ("edge_deletion", 0.50),
                        ("roi_insertion", 0.20),
                    ]:
                        items = [fr for r in sub_res for fr in r["faith_rows"] if fr["kind"] == kind and abs(fr["frac"] - frac) < 1e-6]
                        w = np.array([it["n_subj"] for it in items], dtype=float)
                        faith_rows.append(
                            {
                                "dataset": ds_name, "seed": seed, "kind": kind, "frac": frac,
                                "raw_pp": float(np.average([it["raw_pp"] for it in items], weights=w)),
                                "rand_pp": float(np.average([it["rand_pp"] for it in items], weights=w)),
                                "excess_pp": float(np.average([it["excess_pp"] for it in items], weights=w)),
                            }
                        )
            pd.DataFrame(faith_rows).to_csv(args.output_dir / "faithfulness_per_seed_table11.csv", index=False)

        k_cfg = int(arch_cfg.get("n_granules", 3))
        zref_dim = 2 * int(arch_cfg.get("embed_dim", 32))

        if -1 in cohorts_active and shared["on"].get("behavioral_values") is not None:
            behav_cols = list(shared["on"]["behavioral_cols"])
            behav_table = pd.DataFrame(shared["on"]["behavioral_values"], columns=behav_cols)
            behav_table.insert(0, "participant_id", [str(s) for s in shared["on"]["behavioral_subjects"]])
            on_df = (
                pd.DataFrame(
                    {
                        "participant_id": [str(s) for s in shared["on"]["subjects"]],
                        "label": shared["on"]["labels"],
                    }
                )
                .merge(behav_table, on="participant_id", how="left", sort=False, validate="one_to_one", indicator="_behav_match")
                .reset_index(drop=True)
            )
            if (on_df["_behav_match"] != "both").any():
                missing = on_df.loc[on_df["_behav_match"] != "both", "participant_id"].tolist()
                raise KeyError(f"Unmatched OpenNeuro participant_id(s) in behavioral table: {missing}")
            on_df = on_df.drop(columns=["_behav_match"])
            on_oof = {}
            n_on = len(on_df)
            for seed in all_seeds:
                q_r, q_c, ws_a, zr_a = np.zeros((n_on, k_cfg)), np.zeros((n_on, k_cfg)), np.zeros(n_on), np.zeros((n_on, zref_dim))
                for r in [x for x in interp_recs if x["cohort_idx"] == -1 and x["seed"] == seed]:
                    idx = r["te_idx"]
                    q_r[idx], q_c[idx], ws_a[idx], zr_a[idx] = r["q_raw"], r["q_canon"], r["ws"], r["z_ref_oof"]
                on_oof[seed] = {"q_raw": q_r, "q_canon": q_c, "ws": ws_a, "z_ref": zr_a}
            evaluate_clinical_and_subtyping(
                "openneuro", on_df, OPENNEURO_BEHAV_COLS, on_oof, build_raw_multimodal_features(shared["on"])
            ).to_csv(args.output_dir / "lig_clinical_audit_openneuro_table12.csv", index=False)

        if 0 in cohorts_active and abide_path.exists():
            ab_archive = np.load(abide_path, allow_pickle=False)
            if (
                "clinical_values" in ab_archive
                and "clinical_cols" in ab_archive
                and "clinical_sites" in ab_archive
                and "clinical_subjects" in ab_archive
            ):
                clin_cols = [str(c) for c in ab_archive["clinical_cols"]]
                clin_vals = ab_archive["clinical_values"].astype(np.float64)
                clin_table = pd.DataFrame(clin_vals, columns=clin_cols)
                clin_table.insert(0, "subject_id", [str(s) for s in ab_archive["clinical_subjects"]])
                clin_table.insert(0, "site", [str(s) for s in ab_archive["clinical_sites"]])

                ordered_ab_sites = sorted(
                    list(enumerate(abide_sites)),
                    key=lambda item: ABIDE_SITES.index(item[1]) if item[1] in ABIDE_SITES else len(ABIDE_SITES) + item[0],
                )
                ab_rows = []
                for si, site in ordered_ab_sites:
                    for sid, lab in zip(shared["ab"][site]["subjects"], shared["ab"][site]["labels"]):
                        ab_rows.append({"site": str(site), "site_idx": si, "subject_id": str(sid), "label": int(lab)})
                ab_df = (
                    pd.DataFrame(ab_rows)
                    .merge(
                        clin_table,
                        on=["site", "subject_id"],
                        how="left",
                        sort=False,
                        validate="one_to_one",
                        indicator="_clin_match",
                    )
                    .reset_index(drop=True)
                )
                if (ab_df["_clin_match"] != "both").any():
                    unmatched = ab_df.loc[ab_df["_clin_match"] != "both", ["site", "subject_id"]].to_dict("records")
                    raise KeyError(f"Unmatched ABIDE (site, subject_id) record(s) in clinical table: {unmatched[:5]}")
                ab_df = ab_df.drop(columns=["_clin_match"])
                ab_oof = {}
                for seed in all_seeds:
                    qr_l, qc_l, ws_l, zr_l = [], [], [], []
                    for si, site in ordered_ab_sites:
                        n_s = len(shared["ab"][site]["labels"])
                        qr_s, qc_s, ws_s, zr_s = np.zeros((n_s, k_cfg)), np.zeros((n_s, k_cfg)), np.zeros(n_s), np.zeros((n_s, zref_dim))
                        for r in [x for x in interp_recs if x["cohort_idx"] == si and x["seed"] == seed]:
                            idx = r["te_idx"]
                            qr_s[idx], qc_s[idx], ws_s[idx], zr_s[idx] = r["q_raw"], r["q_canon"], r["ws"], r["z_ref_oof"]
                        qr_l.append(qr_s); qc_l.append(qc_s); ws_l.append(ws_s); zr_l.append(zr_s)
                    ab_oof[seed] = {
                        "q_raw": np.concatenate(qr_l, 0), "q_canon": np.concatenate(qc_l, 0),
                        "ws": np.concatenate(ws_l, 0), "z_ref": np.concatenate(zr_l, 0),
                    }
                ab_raw_x = np.concatenate([build_raw_multimodal_features(shared["ab"][s]) for _, s in ordered_ab_sites], axis=0)
                evaluate_clinical_and_subtyping(
                    "abide", ab_df, ABIDE_CLINICAL_COLS, ab_oof, ab_raw_x
                ).to_csv(args.output_dir / "lig_clinical_audit_abide_table12.csv", index=False)

    print(f"\n[Done] Completed in {time.time() - t0:.1f}s. Outputs saved to {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
