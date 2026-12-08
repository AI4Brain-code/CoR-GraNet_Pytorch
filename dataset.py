#!/usr/bin/env python3
"""Dataset utilities and zero-leakage fold-local calibration for CoR-GraNet."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np
from scipy.special import erfinv
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
import torch
from torch.utils.data import Dataset

ABIDE_SITES = ["KKI", "NYU", "OHSU", "Stanford", "UCLA_1", "UM_1", "Yale"]
ABIDE_SITE_ORDER_PAPER = ["NYU", "KKI", "UM_1", "Stanford", "UCLA_1", "Yale", "OHSU"]


@dataclass
class SiteDataset:
    site: str
    subjects: list[str]
    labels: np.ndarray
    structural_nodes: np.ndarray
    functional_nodes: np.ndarray
    adjacency: np.ndarray
    metadata: np.ndarray
    metadata_keep_raw_indices: tuple[int, ...] = ()


class GraphFeatureDataset(Dataset):
    """PyTorch Dataset wrapper for prepared graph-feature arrays."""

    def __init__(
        self,
        structural: np.ndarray,
        functional: np.ndarray,
        adjacency: np.ndarray,
        metadata: np.ndarray,
        labels: np.ndarray,
    ) -> None:
        self.structural = torch.as_tensor(structural, dtype=torch.float32)
        self.functional = torch.as_tensor(functional, dtype=torch.float32)
        self.adjacency = torch.as_tensor(adjacency, dtype=torch.float32)
        self.metadata = torch.as_tensor(metadata, dtype=torch.float32)
        self.labels = torch.as_tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return int(self.labels.shape[0])

    def __getitem__(self, index: int):
        return (
            self.structural[index],
            self.functional[index],
            self.adjacency[index],
            self.metadata[index],
            self.labels[index],
        )


def precompute_spectral_safe_log_spd(mats: np.ndarray, target_min_eig: float = 0.25) -> np.ndarray:
    """Subject-local spectral-safe Log-Euclidean SPD connectome projection (Eqs. 3-4)."""
    sym = 0.5 * (mats.astype(np.float64) + np.swapaxes(mats.astype(np.float64), -1, -2))
    _, p, _ = sym.shape
    eye = np.eye(p, dtype=np.float64)
    off = sym - np.einsum("nii,ij->nij", sym, eye)
    min_off = np.linalg.eigvalsh(off)[:, 0]
    max_neg = np.maximum(-min_off, 1e-6)
    scale = np.minimum(0.75, (1.0 - target_min_eig) / max_neg)
    spd = eye[None, :, :] + scale[:, None, None] * off
    vals, vecs = np.linalg.eigh(spd)
    vals = np.maximum(vals, 1e-4)
    log_spd = np.einsum("nij,nj,nkj->nik", vecs, np.log(vals), vecs)
    iu, ju = np.triu_indices(p, k=0)
    frob_scale = np.where(iu == ju, 1.0, np.sqrt(2.0))
    return (log_spd[:, iu, ju] * frob_scale[None, :]).astype(np.float32)


def fold_tangent_center_and_scale(
    log_vecs: np.ndarray,
    tr_idx: np.ndarray,
    te_idx: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Fold-local Log-Euclidean tangent centering around the training-fold Frechet mean (Eq. 4)."""
    mu = log_vecs[tr_idx].mean(axis=0, keepdims=True)
    tr_t = (log_vecs[tr_idx] - mu).astype(np.float32)
    te_t = (log_vecs[te_idx] - mu).astype(np.float32)
    rms = float(np.sqrt(np.mean(np.sum(tr_t**2, axis=1))) + 1e-6)
    target_norm = math.sqrt(min(tr_t.shape[1], 64))
    scale = target_norm / rms
    return (tr_t * scale).astype(np.float32), (te_t * scale).astype(np.float32)


def precompute_normalized_adjacencies(
    adj: np.ndarray,
    use_signed: bool = True,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Construct normalized dual-channel signed adjacencies A+ and A- (Eq. 2)."""
    p = adj.shape[-1]
    eye = np.eye(p, dtype=np.float32)[None, :, :]

    def sym_norm(a: np.ndarray) -> np.ndarray:
        deg = np.maximum(a.sum(axis=-1), 1e-6) ** (-0.5)
        return (deg[:, :, None] * a * deg[:, None, :]).astype(np.float32)

    if use_signed:
        pos = np.maximum(adj, 0.0) + eye
        neg = np.maximum(-adj, 0.0) + eye
        return sym_norm(pos), sym_norm(neg)
    return sym_norm(np.abs(adj) + eye), None


def calibrate_per_roi_features(
    train_x: np.ndarray,
    test_x: np.ndarray,
    mode: str = "zscore",
    eps: float = 0.01,
) -> tuple[np.ndarray, np.ndarray]:
    """Fold-local per-ROI feature standardization fitted strictly on training subjects (Eq. 1)."""
    n_tr, r, d = train_x.shape
    n_te = test_x.shape[0]
    tr_flat = np.nan_to_num(train_x.reshape(n_tr, r * d).astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    te_flat = np.nan_to_num(test_x.reshape(n_te, r * d).astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)

    if mode == "zscore":
        mu = tr_flat.mean(axis=0)
        sd = tr_flat.std(axis=0)
        keep = sd > 1e-8
        tr_out = np.zeros_like(tr_flat, dtype=np.float32)
        te_out = np.zeros_like(te_flat, dtype=np.float32)
        tr_out[:, keep] = np.clip((tr_flat[:, keep] - mu[keep]) / sd[keep], -5.0, 5.0).astype(np.float32)
        te_out[:, keep] = np.clip((te_flat[:, keep] - mu[keep]) / sd[keep], -5.0, 5.0).astype(np.float32)
    elif mode == "rank_gaussian":
        tr_out = np.zeros_like(tr_flat, dtype=np.float32)
        te_out = np.zeros_like(te_flat, dtype=np.float32)
        lo, hi = -1.0 + eps, 1.0 - eps
        cdf_vals = (np.arange(n_tr, dtype=np.float64) + 0.5) / n_tr
        for j in range(r * d):
            col_tr = tr_flat[:, j]
            if col_tr.max() <= col_tr.min():
                continue
            sorted_tr = np.sort(col_tr)
            u_tr = np.interp(col_tr, sorted_tr, cdf_vals)
            u_te = np.interp(te_flat[:, j], sorted_tr, cdf_vals)
            z_tr = np.sqrt(2.0) * erfinv(np.clip(2.0 * u_tr - 1.0, lo, hi))
            z_te = np.sqrt(2.0) * erfinv(np.clip(2.0 * u_te - 1.0, lo, hi))
            mu = z_tr.mean()
            sd = max(z_tr.std(), 1e-6)
            tr_out[:, j] = ((z_tr - mu) / sd).astype(np.float32)
            te_out[:, j] = ((z_te - mu) / sd).astype(np.float32)
    elif mode == "global_pooling":
        flat = train_x.reshape(-1, d).astype(np.float64)
        mu = np.nanmean(flat, axis=0)
        sd = np.nanstd(flat, axis=0)
        sd = np.where(sd > 1e-6, sd, 1.0)
        tr_out = np.nan_to_num((train_x - mu) / sd, nan=0.0).astype(np.float32).reshape(n_tr, r * d)
        te_out = np.nan_to_num((test_x - mu) / sd, nan=0.0).astype(np.float32).reshape(n_te, r * d)
    else:
        raise ValueError(f"Unknown calibration mode: {mode}")

    return tr_out.reshape(n_tr, r, d), te_out.reshape(n_te, r, d)


def standardize_metadata_keep_dims(
    train_x: np.ndarray,
    test_x: np.ndarray,
    keep_raw_indices: tuple[int, ...] = (),
) -> tuple[np.ndarray, np.ndarray]:
    if train_x.shape[1] == 0:
        return train_x.astype(np.float32), test_x.astype(np.float32)
    train_x = train_x.astype(np.float32).copy()
    test_x = test_x.astype(np.float32).copy()
    keep_raw = set(keep_raw_indices)
    for i in range(train_x.shape[1]):
        train_col = train_x[:, i]
        test_col = test_x[:, i]
        finite = np.isfinite(train_col)
        fill = float(np.nanmedian(train_col[finite])) if finite.any() else 0.0
        train_col[~finite] = fill
        test_col[~np.isfinite(test_col)] = fill
        if i in keep_raw:
            train_x[:, i] = train_col
            test_x[:, i] = test_col
            continue
        mean = train_col.mean()
        std = train_col.std()
        train_x[:, i] = (train_col - mean) / max(std, 1e-6)
        test_x[:, i] = (test_col - mean) / max(std, 1e-6)
    return train_x.astype(np.float32), test_x.astype(np.float32)


def prep_metadata_fold(
    meta_all: np.ndarray,
    tr_idx: np.ndarray,
    te_idx: np.ndarray,
    dataset: str,
    meta_mode: str = "no_iq",
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Fold-local metadata standardization under primary (no_iq), single-covariate, or IQ sensitivity modes."""
    if meta_mode == "none":
        return None, None
    keep_raw = (6, 7, 8) if dataset != "openneuro" else ()
    tr_m, te_m = standardize_metadata_keep_dims(meta_all[tr_idx], meta_all[te_idx], keep_raw_indices=keep_raw)
    tr_m, te_m = tr_m.copy(), te_m.copy()

    if meta_mode == "no_iq":
        if dataset == "openneuro":
            tr_m[:, [1, 4, 5]] = 0.0
            te_m[:, [1, 4, 5]] = 0.0
        else:
            tr_m[:, 3:6] = 0.0
            tr_m[:, 6:9] = 1.0
            te_m[:, 3:6] = 0.0
            te_m[:, 6:9] = 1.0
    elif meta_mode == "iq_only":
        if dataset == "openneuro":
            tr_m[:, [0, 2, 3, 4, 5]] = 0.0
            te_m[:, [0, 2, 3, 4, 5]] = 0.0
        else:
            tr_m[:, [0, 1, 2, 4, 5]] = 0.0
            tr_m[:, 7:9] = 1.0
            te_m[:, [0, 1, 2, 4, 5]] = 0.0
            te_m[:, 7:9] = 1.0
    elif meta_mode == "full_iq":
        pass
    elif dataset == "openneuro":
        keep_map = {"age": [0, 3], "hand": [2]}
        zero_cols = [c for c in range(6) if c not in keep_map[meta_mode]]
        tr_m[:, zero_cols] = 0.0
        te_m[:, zero_cols] = 0.0
    else:
        if meta_mode == "age":
            tr_m[:, [1, 2, 3, 4, 5]] = 0.0
            tr_m[:, 6:9] = 1.0
            te_m[:, [1, 2, 3, 4, 5]] = 0.0
            te_m[:, 6:9] = 1.0
        elif meta_mode == "sex":
            tr_m[:, [0, 2, 3, 4, 5]] = 0.0
            tr_m[:, 6:9] = 1.0
            te_m[:, [0, 2, 3, 4, 5]] = 0.0
            te_m[:, 6:9] = 1.0
        elif meta_mode == "hand":
            tr_m[:, [0, 1, 3, 4, 5]] = 0.0
            tr_m[:, 6:9] = 1.0
            te_m[:, [0, 1, 3, 4, 5]] = 0.0
            te_m[:, 6:9] = 1.0
        elif meta_mode == "all_iq_only":
            tr_m[:, [0, 1, 2]] = 0.0
            te_m[:, [0, 1, 2]] = 0.0
        else:
            raise ValueError(f"Unknown metadata mode: {meta_mode}")
    return tr_m, te_m


def nw_kernel_td_normative_smri(
    tr_s: np.ndarray,
    te_s: np.ndarray,
    tr_m: np.ndarray | None,
    te_m: np.ndarray | None,
    tr_y: np.ndarray,
    bw: float = 1.5,
    blend: float = 0.35,
) -> tuple[np.ndarray, np.ndarray]:
    """Convex Nadaraya-Watson TD-normative sMRI centering fitted strictly on training-fold TD controls."""
    if tr_m is None or te_m is None or blend <= 0.0:
        return tr_s, te_s
    td = tr_y == 0
    if int(td.sum()) < 6:
        return tr_s, te_s
    d_cols = [0, 2] if tr_m.shape[1] == 6 else [0, 1]
    m_sub_tr = tr_m[:, d_cols].astype(np.float64)
    act = m_sub_tr.std(axis=0) > 1e-6
    if not np.any(act):
        return tr_s, te_s
    m_tr = m_sub_tr[:, act]
    m_te = te_m[:, d_cols][:, act].astype(np.float64)
    m_td = m_tr[td]
    b_tr, b_te = tr_s.shape[0], te_s.shape[0]
    rest = tr_s.shape[1:]
    x_tr_f = tr_s.reshape(b_tr, -1).astype(np.float64)
    x_te_f = te_s.reshape(b_te, -1).astype(np.float64)
    x_td_f = x_tr_f[td]
    td_idx = np.where(td)[0]

    def _norm(m_q: np.ndarray, x_q: np.ndarray, exclude_self_td: bool) -> np.ndarray:
        d2 = ((m_q[:, None, :] - m_td[None, :, :]) ** 2).sum(axis=-1)
        w = np.exp(-0.5 * d2 / (bw**2)) + 0.05
        if exclude_self_td:
            for j, i_tr in enumerate(td_idx):
                w[i_tr, j] = 0.0
        w /= w.sum(axis=1, keepdims=True)
        mu_loc = w @ x_td_f
        return ((1.0 - blend) * x_q + blend * (x_q - mu_loc)).reshape((len(x_q),) + rest).astype(np.float32)

    return _norm(m_tr, x_tr_f, exclude_self_td=True), _norm(m_te, x_te_f, exclude_self_td=False)


def unbiased_stratified_meta_reliability(
    tr_m: np.ndarray | None,
    tr_y: np.ndarray,
    floor_auc: float = 0.70,
    span: float = 0.15,
) -> float:
    """Inner 3-fold stratified CV metadata reliability rho_meta computed strictly on training fold (Eq. 26)."""
    if tr_m is None or tr_m.shape[1] == 0 or len(np.unique(tr_y)) < 2:
        return 0.0
    counts = np.bincount(tr_y.astype(int), minlength=2)
    if counts.min() < 3:
        return 0.0
    x = tr_m.astype(np.float64)
    act = x.std(axis=0) > 1e-6
    if not np.any(act):
        return 0.0
    xa = x[:, act]
    preds = np.zeros(len(tr_y), dtype=np.float64)
    for itr, ival in StratifiedKFold(3, shuffle=True, random_state=0).split(xa, tr_y):
        m = xa[itr].mean(0)
        s = np.clip(xa[itr].std(0), 1e-6, None)
        ztr = (xa[itr] - m) / s
        zva = (xa[ival] - m) / s
        mu1 = ztr[tr_y[itr] == 1].mean(0)
        mu0 = ztr[tr_y[itr] == 0].mean(0)
        w = np.linalg.solve(ztr.T @ ztr / len(ztr) + 0.5 * np.eye(ztr.shape[1]), mu1 - mu0)
        preds[ival] = zva @ w
    auc_in = float(roc_auc_score(tr_y, preds))
    return float(np.clip((auc_in - floor_auc) / max(span, 1e-4), 0.0, 1.0))


def load_openneuro_npz(dataset_npz: Path) -> SiteDataset:
    if not dataset_npz.exists():
        raise FileNotFoundError(f"Missing OpenNeuro dataset file: {dataset_npz}")
    data = np.load(dataset_npz, allow_pickle=False)
    return SiteDataset(
        site="OpenNeuro",
        subjects=[str(subject) for subject in data["subjects"]],
        labels=data["labels"].astype(np.int64),
        structural_nodes=data["structural_nodes"].astype(np.float32),
        functional_nodes=data["functional_nodes"].astype(np.float32),
        adjacency=data["adjacency"].astype(np.float32),
        metadata=data["metadata"].astype(np.float32),
        metadata_keep_raw_indices=(),
    )


def load_abide_cached_site(abide_npz: Path, site: str) -> SiteDataset:
    if not abide_npz.exists():
        raise FileNotFoundError(f"Missing ABIDE dataset file: {abide_npz}")
    data = np.load(abide_npz, allow_pickle=False)
    return SiteDataset(
        site=site,
        subjects=[str(subject) for subject in data[f"{site}_subjects"]],
        labels=data[f"{site}_labels"].astype(np.int64),
        structural_nodes=data[f"{site}_structural_nodes"].astype(np.float32),
        functional_nodes=data[f"{site}_functional_nodes"].astype(np.float32),
        adjacency=data[f"{site}_adjacency"].astype(np.float32),
        metadata=data[f"{site}_metadata"].astype(np.float32),
        metadata_keep_raw_indices=(6, 7, 8),
    )


def load_openneuro_cohort(npz_path: Path, spd_target_min_eig: float = 0.25) -> dict:
    if not npz_path.exists():
        raise FileNotFoundError(f"Missing OpenNeuro NPZ file: {npz_path}")
    d = np.load(npz_path, allow_pickle=False)
    adj = d["adjacency"].astype(np.float32)
    ap, an = precompute_normalized_adjacencies(adj, use_signed=True)
    eye = np.broadcast_to(np.eye(adj.shape[1], dtype=np.float32), adj.shape).copy()
    eye_ap, eye_an = precompute_normalized_adjacencies(eye, use_signed=True)
    return {
        "subjects": [str(s) for s in d["subjects"]],
        "roi_names": [str(r) for r in d["roi_names"]] if "roi_names" in d else [],
        "labels": d["labels"].astype(int),
        "s_nodes": d["structural_nodes"].astype(np.float32),
        "f_nodes": d["functional_nodes"].astype(np.float32),
        "adj": adj,
        "ap": ap,
        "an": an,
        "eye_ap": eye_ap,
        "eye_an": eye_an,
        "log_spd": precompute_spectral_safe_log_spd(adj, target_min_eig=spd_target_min_eig),
        "meta": d["metadata"].astype(np.float32),
        "behavioral_subjects": (
            [str(s) for s in d["behavioral_subjects"]]
            if "behavioral_subjects" in d
            else [str(s) for s in d["subjects"]]
        ),
        "behavioral_cols": [str(c) for c in d["behavioral_cols"]] if "behavioral_cols" in d else [],
        "behavioral_values": d["behavioral_values"].astype(np.float64) if "behavioral_values" in d else None,
    }


def load_abide_cohorts(
    npz_path: Path,
    sites: list[str] | None = None,
    spd_target_min_eig: float = 0.25,
) -> dict[str, dict]:
    if not npz_path.exists():
        raise FileNotFoundError(f"Missing ABIDE NPZ file: {npz_path}")
    d = np.load(npz_path, allow_pickle=False)
    target_sites = ABIDE_SITES if sites is None else sites
    site_data: dict[str, dict] = {}
    for site in target_sites:
        adj = d[f"{site}_adjacency"].astype(np.float32)
        ap, an = precompute_normalized_adjacencies(adj, use_signed=True)
        eye = np.broadcast_to(np.eye(adj.shape[1], dtype=np.float32), adj.shape).copy()
        eye_ap, eye_an = precompute_normalized_adjacencies(eye, use_signed=True)
        site_data[site] = {
            "subjects": [str(s) for s in d[f"{site}_subjects"]],
            "labels": d[f"{site}_labels"].astype(int),
            "s_nodes": d[f"{site}_structural_nodes"].astype(np.float32),
            "f_nodes": d[f"{site}_functional_nodes"].astype(np.float32),
            "adj": adj,
            "ap": ap,
            "an": an,
            "eye_ap": eye_ap,
            "eye_an": eye_an,
            "log_spd": precompute_spectral_safe_log_spd(adj, target_min_eig=spd_target_min_eig),
            "meta": d[f"{site}_metadata"].astype(np.float32),
        }
    return site_data
