#!/usr/bin/env python3
"""General utilities, fold training loop, and interpretability helpers for CoR-GraNet."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans, SpectralClustering
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn.functional as F

from dataset import (
    nw_kernel_td_normative_smri,
    precompute_normalized_adjacencies,
    unbiased_stratified_meta_reliability,
)
from metrics import bh_fdr, kruskal_epsilon_sq
from model import CoRGraNet

DEV_SEEDS = [0, 1, 2, 3, 4]
CONFIRM_SEEDS = [10, 11, 12, 13, 14]
ALL_10_SEEDS = [0, 1, 2, 3, 4, 10, 11, 12, 13, 14]
PERTURB_FRACS = [0.20, 0.40, 0.50]
N_RAND_MASKS = 20


def load_configs(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Missing config file: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def resolve_device(device_spec: str = "cpu") -> torch.device:
    """Resolve 'cpu', 'cuda', 'mps', or 'auto' into a valid torch.device."""
    spec = device_spec.strip().lower()
    if spec == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if spec.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested (--device cuda), but torch.cuda.is_available() is False.")
    if spec == "mps" and not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        raise RuntimeError("MPS requested (--device mps), but torch.backends.mps.is_available() is False.")
    return torch.device(spec)


def state_dict_to_cpu(model: CoRGraNet) -> dict[str, torch.Tensor]:
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def build_optimizer(model: CoRGraNet, optimizer_name: str, lr: float, weight_decay: float) -> torch.optim.Optimizer:
    optimizer_cls = torch.optim.AdamW if optimizer_name == "adamw" else torch.optim.Adam
    return optimizer_cls(model.parameters(), lr=lr, weight_decay=weight_decay)


def parse_fold_filter(spec: str) -> set[int] | None:
    if spec.lower() == "all":
        return None
    return {int(item.strip()) for item in spec.split(",") if item.strip()}


def parse_site_filter(spec: str, available_sites: list[str]) -> list[str]:
    if spec.lower() == "all":
        return available_sites
    requested = [item.strip() for item in spec.split(",") if item.strip()]
    unknown = sorted(set(requested) - set(available_sites))
    if unknown:
        raise ValueError(f"Unknown ABIDE site(s): {', '.join(unknown)}")
    return requested


def load_splits_table(path: Path) -> dict:
    if not path.exists():
        raise FileNotFoundError(f"Missing split index file: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def get_stratified_splits(
    labels: np.ndarray,
    seed: int,
    site_index: int | None = None,
    splits_table: dict | None = None,
    site_name: str | None = None,
    n_splits: int = 5,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Load pre-fixed outer CV split indices from splits_10seeds.json (with StratifiedKFold fallback for custom seeds)."""
    if splits_table is not None:
        cohort_entry = (
            splits_table.get("openneuro")
            if site_index is None
            else splits_table.get("abide_sitewise", {}).get(site_name or "")
        )
        if cohort_entry is not None:
            expected_n = int(cohort_entry.get("n_subjects", len(labels)))
            if expected_n != len(labels):
                raise ValueError(f"Split table subject count mismatch: expected {expected_n}, got {len(labels)}")
            seed_folds = cohort_entry.get("splits", {}).get(str(seed))
            if seed_folds is not None:
                ordered = sorted(seed_folds, key=lambda item: int(item["fold"]))
                return [
                    (np.asarray(item["train_idx"], dtype=int), np.asarray(item["test_idx"], dtype=int))
                    for item in ordered
                ]
    effective_seed = seed if site_index is None else (seed + site_index * 10000)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=effective_seed)
    return list(cv.split(np.zeros(len(labels)), labels))


def minmax_scale(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    lo, hi = float(np.nanmin(v)), float(np.nanmax(v))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi - lo < 1e-12:
        return np.zeros_like(v)
    return (v - lo) / (hi - lo)


def train_and_eval_fold(
    model: CoRGraNet,
    tr_s: np.ndarray,
    tr_f: np.ndarray,
    tr_adj: np.ndarray,
    tr_tan: np.ndarray,
    tr_m: np.ndarray | None,
    tr_y: np.ndarray,
    te_s: np.ndarray,
    te_f: np.ndarray,
    te_adj: np.ndarray,
    te_tan: np.ndarray,
    te_m: np.ndarray | None,
    seed: int,
    epochs: int | None = None,
    lr: float | None = None,
    ridge_lambda: float | None = None,
    s_ridge_scale: float | None = None,
    aux_weight: float | None = None,
    use_swa: bool = True,
    apply_td_deconf: bool = True,
    precomputed_adj: tuple | None = None,
    device: torch.device | str = "cpu",
    arch_cfg: dict | None = None,
    opt_cfg: dict | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    """Train CoR-GraNet on one outer training fold and evaluate on held-out test subjects (Section 3.4)."""
    dev = torch.device(device) if isinstance(device, str) else device
    ac = arch_cfg or {}
    oc = opt_cfg or {}
    epochs_eff = int(oc.get("epochs", 65)) if epochs is None else int(epochs)
    lr_eff = float(oc.get("base_lr", 2.0e-3)) if lr is None else float(lr)
    wd_eff = float(oc.get("weight_decay", 2.0e-2))
    warmup_frac = float(oc.get("warmup_fraction", 0.10))
    swa_frac = float(oc.get("swa_start_fraction", 0.70))
    grad_clip = float(oc.get("grad_clip_norm", 2.0))
    label_smooth = float(oc.get("label_smoothing", 0.05))
    ridge_eff = float(oc.get("ridge_lambda", 0.20)) if ridge_lambda is None else float(ridge_lambda)
    s_ridge_eff = float(oc.get("structural_ridge_scale", 0.035)) if s_ridge_scale is None else float(s_ridge_scale)
    aux_eff = float(oc.get("aux_loss_weight", 0.15)) if aux_weight is None else float(aux_weight)
    cmp_w_cfg = float(oc.get("lig_compactness_weight", 0.004))
    bal_w_cfg = float(oc.get("lig_balance_weight", 0.004))
    opt_name = str(oc.get("optimizer", "AdamW")).strip().lower()
    nw_bw = float(ac.get("nw_normative_bandwidth", 1.5))
    nw_blend = float(ac.get("nw_normative_blend", 0.35))
    meta_floor = float(ac.get("meta_reliability_floor_auc", 0.70))
    meta_span = float(ac.get("meta_reliability_span", 0.15))

    mode = model.cfg.ablation_mode
    loco = model.loco
    if apply_td_deconf and tr_m is not None and mode in ("full", "direct_fusion"):
        tr_s, te_s = nw_kernel_td_normative_smri(tr_s, te_s, tr_m, te_m, tr_y, bw=nw_bw, blend=nw_blend)

    torch.manual_seed(seed)
    np.random.seed(seed)
    model.rho_meta = unbiased_stratified_meta_reliability(tr_m, tr_y, floor_auc=meta_floor, span=meta_span)
    if loco == "wo_cor_reuse":
        aux_eff = 0.0

    if precomputed_adj is not None:
        tr_ap, tr_an, te_ap, te_an = precomputed_adj
    elif mode == "structural_only":
        eye_tr = np.broadcast_to(np.eye(tr_adj.shape[1], dtype=np.float32), tr_adj.shape).copy()
        eye_te = np.broadcast_to(np.eye(te_adj.shape[1], dtype=np.float32), te_adj.shape).copy()
        tr_ap, tr_an = precompute_normalized_adjacencies(eye_tr, use_signed=model.cfg.use_signed_adj)
        te_ap, te_an = precompute_normalized_adjacencies(eye_te, use_signed=model.cfg.use_signed_adj)
    else:
        tr_ap, tr_an = precompute_normalized_adjacencies(tr_adj, use_signed=model.cfg.use_signed_adj)
        te_ap, te_an = precompute_normalized_adjacencies(te_adj, use_signed=model.cfg.use_signed_adj)

    model = model.to(dev)
    bilin_p, meta_p, gate_p, core_p, nd_p = [], [], [], [], []
    tan_ridge_p, head_ridge_p, s_ridge_p, bilin_ridge_p = [], [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "bilin_joint" in name:
            bilin_p.append(p)
        elif any(k in name for k in ("meta_head", "metadata_adapter", "modal_logit_gate")):
            meta_p.append(p)
        elif any(k in name for k in ("func_scale_fusion", "fusion_weights", "global_logit", "roi_mix", "neg_gate", "interact_scale")):
            gate_p.append(p)
        elif p.ndim <= 1 or "norm" in name or "bias" in name or "log_temp" in name:
            nd_p.append(p)
        else:
            core_p.append(p)

        if p.ndim >= 2:
            if "connectome_encoder.proj" in name:
                tan_ridge_p.append(p)
            elif any(k in name for k in ("dev_roi", "roi_readout", "global_mean_proj", "classifier", "coupled_classifier", "meta_head")):
                head_ridge_p.append(p)
            elif "structural_encoder" in name:
                s_ridge_p.append(p)
            elif "bilin_joint" in name:
                bilin_ridge_p.append(p)

    opt_cls = torch.optim.AdamW if opt_name == "adamw" else torch.optim.Adam
    opt = opt_cls(
        [
            {"params": bilin_p, "lr": lr_eff * 2.5, "weight_decay": wd_eff},
            {"params": meta_p, "lr": lr_eff * 5.0, "weight_decay": wd_eff},
            {"params": gate_p, "lr": lr_eff * 3.0, "weight_decay": 0.0},
            {"params": core_p, "lr": lr_eff, "weight_decay": wd_eff},
            {"params": nd_p, "lr": lr_eff, "weight_decay": 0.0},
        ],
        lr=lr_eff,
    )
    base_lrs = [lr_eff * 2.5, lr_eff * 5.0, lr_eff * 3.0, lr_eff, lr_eff]

    counts = np.bincount(tr_y, minlength=2).astype(np.float32)
    inv = 1.0 / np.clip(counts, 1.0, None)
    cw = torch.tensor(inv / inv.sum() * 2.0, dtype=torch.float32, device=dev)

    t_tr_s = torch.from_numpy(tr_s).to(device=dev, dtype=torch.float32)
    t_tr_f = torch.from_numpy(tr_f).to(device=dev, dtype=torch.float32)
    t_tr_ap = torch.from_numpy(tr_ap).to(device=dev, dtype=torch.float32)
    t_tr_an = torch.from_numpy(tr_an).to(device=dev, dtype=torch.float32) if tr_an is not None else None
    t_tr_tan = torch.from_numpy(tr_tan).to(device=dev, dtype=torch.float32)
    t_tr_y = torch.from_numpy(tr_y.astype(np.int64)).to(device=dev)
    t_tr_m = torch.from_numpy(tr_m).to(device=dev, dtype=torch.float32) if tr_m is not None else None

    t_te_s = torch.from_numpy(te_s).to(device=dev, dtype=torch.float32)
    t_te_f = torch.from_numpy(te_f).to(device=dev, dtype=torch.float32)
    t_te_ap = torch.from_numpy(te_ap).to(device=dev, dtype=torch.float32)
    t_te_an = torch.from_numpy(te_an).to(device=dev, dtype=torch.float32) if te_an is not None else None
    t_te_tan = torch.from_numpy(te_tan).to(device=dev, dtype=torch.float32)
    t_te_m = torch.from_numpy(te_m).to(device=dev, dtype=torch.float32) if te_m is not None else None

    swa_start = int(epochs_eff * swa_frac)
    swa_state: dict[str, torch.Tensor] | None = None
    swa_count = 0
    n_tr = float(len(tr_y))
    s_in = float(tr_s.shape[-1])
    gran_w = 0.0 if loco in ("wo_lig", "wo_lig_reg") else cmp_w_cfg
    bal_w = 0.0 if loco in ("wo_lig", "wo_lig_reg") else bal_w_cfg
    use_spd = model.cfg.use_tangent_branch and (loco != "wo_spd") and (model.connectome_encoder is not None)
    conn_aux_w = (1.0 if model.cfg.n_nodes >= 64 else 0.20) if use_spd else 0.0
    tan_coef = (1.25 if model.cfg.n_nodes < 64 else ridge_eff) / n_tr
    head_coef = ridge_eff / n_tr
    s_coef = (s_ridge_eff * s_in) / n_tr
    bilin_coef = 0.20 / n_tr
    unif_q = torch.full((model.cfg.n_granules,), 1.0 / model.cfg.n_granules, dtype=torch.float32, device=dev)

    for ep in range(epochs_eff):
        warmup = max(int(epochs_eff * warmup_frac), 1)
        if ep < warmup:
            factor = float(ep + 1) / warmup
        else:
            factor = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (ep - warmup) / max(epochs_eff - warmup, 1)))
        for pg, blr in zip(opt.param_groups, base_lrs):
            pg["lr"] = blr * factor

        model.train()
        opt.zero_grad()
        logits = model(t_tr_s, t_tr_f, t_tr_ap, t_tr_an, t_tr_tan, t_tr_m)
        out = model.last_outputs

        if (
            model.rho_meta > 0.0
            and model.meta_head is not None
            and t_tr_m is not None
            and mode != "metadata_only"
            and loco != "wo_decoupled_head"
        ):
            alpha_p = 0.35 * model.rho_meta
            sup_loss = (
                (1.0 - alpha_p) * F.cross_entropy(logits, t_tr_y, weight=cw, label_smoothing=label_smooth)
                + alpha_p * F.cross_entropy(out["logits_img"], t_tr_y, weight=cw, label_smoothing=label_smooth)
                + (0.35 * model.rho_meta) * F.cross_entropy(out["logits_meta"], t_tr_y, weight=cw, label_smoothing=label_smooth)
            )
        else:
            sup_loss = F.cross_entropy(logits, t_tr_y, weight=cw, label_smoothing=label_smooth)

        aux_loss = logits.new_tensor(0.0)
        if aux_eff > 0.0:
            aux_parts, aux_wts = [], []
            if mode in ("full", "direct_fusion", "structural_only"):
                aux_parts.append(F.cross_entropy(out["aux_s_logits"], t_tr_y, weight=cw, label_smoothing=label_smooth))
                aux_wts.append(1.0)
            if mode in ("full", "direct_fusion", "functional_only"):
                aux_parts.append(F.cross_entropy(out["aux_f_node_logits"], t_tr_y, weight=cw, label_smoothing=label_smooth))
                aux_wts.append(1.0)
                if conn_aux_w > 0.0:
                    aux_parts.append(F.cross_entropy(out["aux_f_conn_logits"], t_tr_y, weight=cw, label_smoothing=label_smooth))
                    aux_wts.append(conn_aux_w)
            if aux_parts:
                aux_loss = sum(w * l for w, l in zip(aux_wts, aux_parts)) / max(sum(aux_wts), 1e-6)

        compact = (out["distances"] * out["membership"]).sum(dim=1).mean()
        mq = out["membership"].mean(dim=0)
        bal = F.kl_div((mq + 1e-8).log(), unif_q, reduction="batchmean")

        ridge = logits.new_tensor(0.0)
        if ridge_eff > 0.0:
            if tan_ridge_p:
                ridge = ridge + tan_coef * sum(p.square().sum() for p in tan_ridge_p)
            if head_ridge_p:
                ridge = ridge + head_coef * sum(p.square().sum() for p in head_ridge_p)
            if s_ridge_p:
                ridge = ridge + s_coef * sum(p.square().sum() for p in s_ridge_p)
            if bilin_ridge_p:
                ridge = ridge + bilin_coef * sum(p.square().sum() for p in bilin_ridge_p)

        loss = sup_loss + aux_eff * aux_loss + gran_w * compact + bal_w * bal + ridge
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        opt.step()

        if use_swa and ep >= swa_start:
            with torch.no_grad():
                if swa_state is None:
                    swa_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                else:
                    for k, v in model.state_dict().items():
                        swa_state[k].add_(v.detach())
                swa_count += 1

    if use_swa and swa_state is not None:
        model.load_state_dict({k: (v / swa_count if v.is_floating_point() else v) for k, v in swa_state.items()})

    model.eval()
    with torch.no_grad():
        te_logits = model(t_te_s, t_te_f, t_te_ap, t_te_an, t_te_tan, t_te_m)
        probs = F.softmax(te_logits, dim=1)[:, 1].cpu().numpy()
        out = model.last_outputs
        diag = {
            "rho_meta": float(model.rho_meta),
            "func_gate_node_mean": float(out["func_gate"].mean().item()),
            "ws_mean": float(out["fusion_weights"][:, 0].mean().item()),
            "wf_mean": float(out["fusion_weights"][:, 1].mean().item()),
        }
    return probs, diag


def evaluate_fold_interpretability(
    model: CoRGraNet,
    tr_s_cal: np.ndarray,
    te_s_cal: np.ndarray,
    te_f_cal: np.ndarray,
    tr_m: np.ndarray | None,
    te_m: np.ndarray | None,
    tr_y: np.ndarray,
    te_ap: np.ndarray,
    te_an: np.ndarray | None,
    te_tan: np.ndarray,
    te_idx: np.ndarray,
    rng: np.random.Generator,
    run_perturbations: bool = True,
    device: torch.device | str = "cpu",
    arch_cfg: dict | None = None,
) -> dict:
    """Extract held-out ROI saliency, TopoAttn, LIG memberships, and perturbation-faithfulness shifts (Section 4.6)."""
    dev = torch.device(device) if isinstance(device, str) else device
    ac = arch_cfg or {}
    nw_bw = float(ac.get("nw_normative_bandwidth", 1.5))
    nw_blend = float(ac.get("nw_normative_blend", 0.35))
    model = model.to(dev)
    model.eval()
    _, te_s_eff = nw_kernel_td_normative_smri(tr_s_cal, te_s_cal, tr_m, te_m, tr_y, bw=nw_bw, blend=nw_blend)

    t_s = torch.from_numpy(te_s_eff).to(device=dev, dtype=torch.float32).clone().detach().requires_grad_(True)
    t_f = torch.from_numpy(te_f_cal).to(device=dev, dtype=torch.float32).clone().detach().requires_grad_(True)
    t_ap = torch.from_numpy(te_ap).to(device=dev, dtype=torch.float32)
    t_an = torch.from_numpy(te_an).to(device=dev, dtype=torch.float32) if te_an is not None else None
    t_c = torch.from_numpy(te_tan).to(device=dev, dtype=torch.float32).clone().detach().requires_grad_(True)
    t_m = torch.from_numpy(te_m).to(device=dev, dtype=torch.float32) if te_m is not None else None

    logits = model(t_s, t_f, t_ap, t_an, t_c, t_m)
    probs = torch.softmax(logits, dim=1)
    pred_cls = probs.argmax(dim=1)
    base_p_np = probs.gather(1, pred_cls.unsqueeze(1)).squeeze(1).detach().cpu().numpy()
    pred_np = pred_cls.detach().cpu().numpy()

    with torch.no_grad():
        _, z_s_nodes = model.structural_encoder(t_s.detach(), t_ap, t_an)
        _, z_f_nodes = model.functional_node_encoder(t_f.detach(), t_ap, t_an)
        att_s = torch.softmax(model.structural_encoder.topo_attn(z_s_nodes), dim=1).squeeze(-1).cpu().numpy()
        att_f = torch.softmax(model.functional_node_encoder.topo_attn(z_f_nodes), dim=1).squeeze(-1).cpu().numpy()
        lo = model.last_outputs
        q_oof = lo["membership"].detach().cpu().numpy()
        fw_oof = lo["fusion_weights"].detach().cpu().numpy()
        z_ref_oof = lo["z_refined"].detach().cpu().numpy()
        omega_ws = torch.softmax(model.granule_fusion.fusion_weights.detach(), dim=1)[:, 0].cpu().numpy()

    # ASD-logit L1 input-gradient saliency (Tables 8 & 10)
    gs_l1, gf_l1 = torch.autograd.grad(logits[:, 1].sum(), (t_s, t_f), retain_graph=run_perturbations)
    s_grad_l1 = gs_l1.detach().abs().sum(dim=-1).cpu().numpy()
    f_grad_l1 = gf_l1.detach().abs().sum(dim=-1).cpu().numpy()

    faith_rows = []
    if run_perturbations:
        model.zero_grad()
        logits.gather(1, pred_cls.unsqueeze(1)).sum().backward()
        gs_pred = (t_s.grad.abs() * t_s.detach().abs()).sum(dim=-1).cpu().numpy()
        gf_pred = (t_f.grad.abs() * t_f.detach().abs()).sum(dim=-1).cpu().numpy()
        gs_n = gs_pred / np.clip(gs_pred.sum(axis=1, keepdims=True), 1e-8, None)
        gf_n = gf_pred / np.clip(gf_pred.sum(axis=1, keepdims=True), 1e-8, None)
        roi_grad = 0.5 * (gs_n + gf_n)
        edge_grad = (t_c.grad.abs() * t_c.detach().abs()).cpu().numpy()
        b, n_rois = roi_grad.shape
        n_edges = edge_grad.shape[1]

        def _eval_prob(s_arr: np.ndarray, f_arr: np.ndarray, c_arr: np.ndarray) -> np.ndarray:
            with torch.no_grad():
                lg = model(
                    torch.from_numpy(s_arr).to(device=dev, dtype=torch.float32),
                    torch.from_numpy(f_arr).to(device=dev, dtype=torch.float32),
                    t_ap,
                    t_an,
                    torch.from_numpy(c_arr).to(device=dev, dtype=torch.float32),
                    t_m,
                )
                pr = torch.softmax(lg, dim=1).cpu().numpy()
            return pr[np.arange(b), pred_np]

        for frac in PERTURB_FRACS:
            k = max(1, int(round(n_rois * frac)))
            s_del, f_del = te_s_eff.copy(), te_f_cal.copy()
            for i in range(b):
                top_g = np.argsort(-roi_grad[i])[:k]
                s_del[i, top_g, :] = 0.0
                f_del[i, top_g, :] = 0.0
            drop_top = base_p_np - _eval_prob(s_del, f_del, te_tan)
            rand_drops = []
            for _ in range(N_RAND_MASKS):
                s_r, f_r = te_s_eff.copy(), te_f_cal.copy()
                for i in range(b):
                    r_idx = rng.choice(n_rois, size=k, replace=False)
                    s_r[i, r_idx, :] = 0.0
                    f_r[i, r_idx, :] = 0.0
                rand_drops.append(base_p_np - _eval_prob(s_r, f_r, te_tan))
            drop_rand = np.mean(rand_drops, axis=0)
            faith_rows.append(
                {
                    "kind": "roi_deletion",
                    "frac": frac,
                    "n_subj": b,
                    "raw_pp": float(drop_top.mean() * 100.0),
                    "rand_pp": float(drop_rand.mean() * 100.0),
                    "excess_pp": float((drop_top - drop_rand).mean() * 100.0),
                }
            )

        for frac in PERTURB_FRACS:
            k = max(1, int(round(n_edges * frac)))
            c_del = te_tan.copy()
            for i in range(b):
                c_del[i, np.argsort(-edge_grad[i])[:k]] = 0.0
            drop_top = base_p_np - _eval_prob(te_s_eff, te_f_cal, c_del)
            rand_drops = []
            for _ in range(N_RAND_MASKS):
                c_r = te_tan.copy()
                for i in range(b):
                    c_r[i, rng.choice(n_edges, size=k, replace=False)] = 0.0
                rand_drops.append(base_p_np - _eval_prob(te_s_eff, te_f_cal, c_r))
            drop_rand = np.mean(rand_drops, axis=0)
            faith_rows.append(
                {
                    "kind": "edge_deletion",
                    "frac": frac,
                    "n_subj": b,
                    "raw_pp": float(drop_top.mean() * 100.0),
                    "rand_pp": float(drop_rand.mean() * 100.0),
                    "excess_pp": float((drop_top - drop_rand).mean() * 100.0),
                }
            )

        k20 = max(1, int(round(n_rois * 0.20)))
        zero_p = _eval_prob(np.zeros_like(te_s_eff), np.zeros_like(te_f_cal), te_tan)
        s_ins, f_ins = np.zeros_like(te_s_eff), np.zeros_like(te_f_cal)
        for i in range(b):
            top_g = np.argsort(-roi_grad[i])[:k20]
            s_ins[i, top_g, :] = te_s_eff[i, top_g, :]
            f_ins[i, top_g, :] = te_f_cal[i, top_g, :]
        gain_top = _eval_prob(s_ins, f_ins, te_tan) - zero_p
        rand_gains = []
        for _ in range(N_RAND_MASKS):
            s_r, f_r = np.zeros_like(te_s_eff), np.zeros_like(te_f_cal)
            for i in range(b):
                r_idx = rng.choice(n_rois, size=k20, replace=False)
                s_r[i, r_idx, :] = te_s_eff[i, r_idx, :]
                f_r[i, r_idx, :] = te_f_cal[i, r_idx, :]
            rand_gains.append(_eval_prob(s_r, f_r, te_tan) - zero_p)
        gain_rand = np.mean(rand_gains, axis=0)
        faith_rows.append(
            {
                "kind": "roi_insertion",
                "frac": 0.20,
                "n_subj": b,
                "raw_pp": float(gain_top.mean() * 100.0),
                "rand_pp": float(gain_rand.mean() * 100.0),
                "excess_pp": float((gain_top - gain_rand).mean() * 100.0),
            }
        )

    canon_order = np.argsort(omega_ws)
    return {
        "te_idx": te_idx,
        "s_grad": s_grad_l1,
        "f_grad": f_grad_l1,
        "att_s": att_s,
        "att_f": att_f,
        "q_raw": q_oof,
        "q_canon": q_oof[:, canon_order],
        "ws": fw_oof[:, 0],
        "z_ref_oof": z_ref_oof,
        "faith_rows": faith_rows,
    }


def build_raw_multimodal_features(d: dict) -> np.ndarray:
    s_mean = d["s_nodes"].mean(axis=1)
    f_mean = d["f_nodes"].mean(axis=1)
    iu = np.triu_indices(d["adj"].shape[1], 1)
    fc_vals = d["adj"][:, iu[0], iu[1]]
    fc_sum = np.column_stack(
        [
            np.nanmean(fc_vals, axis=1),
            np.nanstd(fc_vals, axis=1),
            np.nanmean(np.abs(fc_vals), axis=1),
            np.nanpercentile(fc_vals, 90, axis=1),
        ]
    )
    raw = np.nan_to_num(np.concatenate([s_mean, f_mean, fc_sum], axis=1), nan=0.0, posinf=0.0, neginf=0.0)
    return StandardScaler().fit_transform(raw)


def evaluate_clinical_and_subtyping(
    ds_name: str,
    clin_df: pd.DataFrame,
    clin_cols: list[tuple[str, str]],
    per_seed_oof: dict[int, dict[str, np.ndarray]],
    raw_x: np.ndarray,
) -> pd.DataFrame:
    """Compare out-of-fold LIG routing against K=3 clustering baselines on external clinical/behavioral scales."""
    seeds = sorted(per_seed_oof.keys())
    k_eff = int(per_seed_oof[seeds[0]]["q_raw"].shape[1])
    df = clin_df.copy().reset_index(drop=True)

    methods_labels: dict[tuple[str, str], list[np.ndarray]] = {
        ("CoR-GraNet LIGs", "learned_lig"): [],
        ("K-Means", "raw_multimodal"): [],
        ("GMM (soft)", "raw_multimodal"): [],
        ("Ward", "raw_multimodal"): [],
        ("Spectral", "raw_multimodal"): [],
        ("K-Means", "learned_u"): [],
        ("GMM (soft)", "learned_u"): [],
        ("Ward", "learned_u"): [],
        ("Spectral", "learned_u"): [],
    }
    sil_scores = {k: [] for k in methods_labels}
    ws_eps2_scores = {k: [] for k in methods_labels}

    for s in seeds:
        u_mat = StandardScaler().fit_transform(per_seed_oof[s]["z_ref"])
        ws_s = per_seed_oof[s]["ws"]
        lig_raw = per_seed_oof[s]["q_raw"].argmax(axis=1)
        methods_labels[("CoR-GraNet LIGs", "learned_lig")].append(lig_raw)
        sil_scores[("CoR-GraNet LIGs", "learned_lig")].append(
            float(silhouette_score(u_mat, lig_raw)) if len(np.unique(lig_raw)) >= 2 else 0.0
        )
        _, _, ep2 = kruskal_epsilon_sq([ws_s[lig_raw == g] for g in range(k_eff)])
        ws_eps2_scores[("CoR-GraNet LIGs", "learned_lig")].append(0.0 if np.isnan(ep2) else ep2)

        for space_name, x_sp in [("raw_multimodal", raw_x), ("learned_u", u_mat)]:
            km = KMeans(n_clusters=k_eff, n_init=20, random_state=100 + s).fit_predict(x_sp)
            gm = GaussianMixture(n_components=k_eff, covariance_type="diag", n_init=10, random_state=100 + s).fit_predict(x_sp)
            wd = AgglomerativeClustering(n_clusters=k_eff, linkage="ward").fit_predict(x_sp)
            sp = SpectralClustering(
                n_clusters=k_eff, affinity="nearest_neighbors", n_neighbors=min(10, len(x_sp) - 1), random_state=100 + s
            ).fit_predict(x_sp)
            for mname, labs in [("K-Means", km), ("GMM (soft)", gm), ("Ward", wd), ("Spectral", sp)]:
                key = (mname, space_name)
                methods_labels[key].append(labs)
                sil_scores[key].append(float(silhouette_score(x_sp, labs)) if len(np.unique(labs)) >= 2 else 0.0)
                _, _, ep2_m = kruskal_epsilon_sq([ws_s[labs == g] for g in range(k_eff)])
                ws_eps2_scores[key].append(0.0 if np.isnan(ep2_m) else ep2_m)

    sub_rows = []
    for key, lab_list in methods_labels.items():
        mname, sname = key
        aris = [
            float(adjusted_rand_score(lab_list[i], lab_list[j]))
            for i in range(len(lab_list))
            for j in range(i + 1, len(lab_list))
        ]
        rep_labs = (
            np.mean([per_seed_oof[s]["q_canon"] for s in seeds], axis=0).argmax(axis=1)
            if mname == "CoR-GraNet LIGs"
            else lab_list[0]
        )
        pvals_m, scale_names = [], []
        for col, scope in clin_cols:
            sdf = df[df["label"] == 1] if scope == "ASD_only" else df
            idx_sub = sdf.index.to_numpy()
            vals = sdf[col].to_numpy()
            glabs = rep_labs[idx_sub]
            _, pv, _ = kruskal_epsilon_sq([vals[glabs == g] for g in range(k_eff)])
            if np.isfinite(pv):
                pvals_m.append(pv)
                scale_names.append(col)
        qfdr_m = bh_fdr(pvals_m)
        sub_rows.append(
            {
                "dataset": ds_name,
                "method": mname,
                "space": sname,
                "silhouette": float(np.mean(sil_scores[key])),
                "cross_seed_ari": float(np.mean(aris)) if aris else np.nan,
                "ws_eps2": float(np.mean(ws_eps2_scores[key])),
                "nominal_sig": f"{int(sum(p < 0.05 for p in pvals_m))}/{len(pvals_m)}",
                "fdr_sig": f"{int(sum(q < 0.05 for q in qfdr_m if np.isfinite(q)))}/{len(pvals_m)}",
                "min_p": float(min(pvals_m)) if pvals_m else np.nan,
                "min_q": float(min(qfdr_m)) if qfdr_m else np.nan,
                "top_scale": scale_names[int(np.argmin(pvals_m))] if pvals_m else "",
            }
        )
    return pd.DataFrame(sub_rows)
