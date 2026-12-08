#!/usr/bin/env python3
"""Evaluation metrics and non-parametric statistical tests for ASD/TD classification."""

from __future__ import annotations

import numpy as np
from scipy import stats
from scipy.stats import friedmanchisquare, rankdata, wilcoxon
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)


def metrics_from_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray | None = None,
) -> dict[str, float | int]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    metrics: dict[str, float | int] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "specificity": float(tn / max(tn + fp, 1)),
        "mcc": float(matthews_corrcoef(y_true, y_pred)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }
    if y_score is not None and len(np.unique(y_true)) == 2:
        metrics["auc"] = float(roc_auc_score(y_true, y_score))
    return metrics


def mean_std(rows: list[dict], metric: str) -> tuple[float, float]:
    values = np.asarray([row[metric] for row in rows if metric in row], dtype=float)
    return float(np.nanmean(values)), float(np.nanstd(values, ddof=1)) if len(values) > 1 else 0.0


def summarize_folds(rows: list[dict]) -> dict[str, float]:
    summary = {}
    for metric in ["accuracy", "balanced_accuracy", "f1", "precision", "recall", "specificity", "mcc", "auc"]:
        if any(metric in row for row in rows):
            mean, std = mean_std(rows, metric)
            summary[f"{metric}_mean"] = mean
            summary[f"{metric}_std"] = std
    return summary


def weighted_site_summary(site_rows: list[dict], metric: str) -> tuple[float, float]:
    weights = np.asarray([row["n"] for row in site_rows], dtype=float)
    values = np.asarray([row[f"{metric}_mean"] for row in site_rows], dtype=float)
    norm_weights = weights / weights.sum()
    mean = float(np.nansum(values * norm_weights))
    std = float(np.sqrt(np.nansum(weights * (values - mean) ** 2) / np.nansum(weights)))
    return mean, std


def calc_fold_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    return {
        "BA": float(balanced_accuracy_score(y_true, y_pred)),
        "Macro_F1": float(f1_score(y_true, y_pred, average="macro")),
        "MCC": float(matthews_corrcoef(y_true, y_pred)),
        "AUC": float(roc_auc_score(y_true, y_prob)),
    }


def exact_paired_wilcoxon(diff: np.ndarray) -> float:
    nz = diff[np.abs(diff) > 1e-12]
    if len(nz) == 0:
        return 1.0
    return float(wilcoxon(nz, alternative="two-sided", method="exact").pvalue)


def friedman_omnibus(method_blocks: list[np.ndarray]) -> tuple[float, float]:
    stat, pval = friedmanchisquare(*method_blocks)
    return float(stat), float(pval)


def bh_fdr(pvals: list[float]) -> list[float]:
    arr = np.asarray(pvals, dtype=float)
    out = np.full(len(arr), np.nan)
    valid = np.isfinite(arr)
    m = int(valid.sum())
    if m == 0:
        return out.tolist()
    pv = arr[valid]
    order = np.argsort(pv)
    ranked = pv[order]
    adj = np.empty(m, dtype=float)
    prev = 1.0
    for i in range(m - 1, -1, -1):
        prev = min(prev, ranked[i] * m / (i + 1))
        adj[i] = prev
    inv = np.empty(m, dtype=float)
    inv[order] = adj
    out[valid] = np.clip(inv, 0.0, 1.0)
    return out.tolist()


def kruskal_epsilon_sq(groups: list[np.ndarray]) -> tuple[float, float, float]:
    clean = [g[np.isfinite(g)] for g in groups if np.isfinite(g).sum() >= 2]
    if len(clean) < 2:
        return np.nan, np.nan, np.nan
    all_v = np.concatenate(clean)
    if np.nanstd(all_v) < 1e-12:
        return 0.0, 1.0, 0.0
    h_val, p_val = stats.kruskal(*clean)
    n = len(all_v)
    k = len(clean)
    eps2 = max(0.0, (h_val - k + 1) / max(1, n - k))
    return float(h_val), float(p_val), float(eps2)


def _fast_ba_mcc_auc_batch(
    y: np.ndarray,
    preds: np.ndarray,
    probs: np.ndarray,
) -> tuple[float, float, float]:
    pos = y == 1
    neg = ~pos
    n_pos, n_neg = float(pos.sum()), float(neg.sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5, 0.0, 0.5
    tp = preds[:, pos].sum(axis=1).astype(np.float64)
    fn = n_pos - tp
    fp = preds[:, neg].sum(axis=1).astype(np.float64)
    tn = n_neg - fp
    ba = 0.5 * (tp / n_pos + tn / n_neg)
    denom = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = np.where(denom > 0, (tp * tn - fp * fn) / np.where(denom > 0, denom, 1.0), 0.0)
    ranks = rankdata(probs, axis=1)
    auc = (ranks[:, pos].sum(axis=1) - n_pos * (n_pos + 1.0) / 2.0) / (n_pos * n_neg)
    return float(ba.mean()), float(mcc.mean()), float(auc.mean())


def bootstrap_and_permutation_openneuro(
    y: np.ndarray,
    oof_mat: np.ndarray,
    n_rep: int = 5000,
    rng_seed: int = 2026,
) -> dict[str, float | int | str]:
    rng = np.random.default_rng(rng_seed)
    preds = (oof_mat >= 0.5).astype(np.int32)
    obs_ba, obs_mcc, obs_auc = _fast_ba_mcc_auc_batch(y, preds, oof_mat)
    idx0, idx1 = np.where(y == 0)[0], np.where(y == 1)[0]
    b_ba, b_mcc, b_auc = np.empty(n_rep), np.empty(n_rep), np.empty(n_rep)
    for r in range(n_rep):
        bi = np.concatenate([rng.choice(idx0, len(idx0), True), rng.choice(idx1, len(idx1), True)])
        b_ba[r], b_mcc[r], b_auc[r] = _fast_ba_mcc_auc_batch(y[bi], preds[:, bi], oof_mat[:, bi])
    c_ba = c_mcc = c_auc = 0
    for _ in range(n_rep):
        yp = rng.permutation(y)
        ba, mcc, auc = _fast_ba_mcc_auc_batch(yp, preds, oof_mat)
        c_ba += int(ba >= obs_ba)
        c_mcc += int(mcc >= obs_mcc)
        c_auc += int(auc >= obs_auc)
    p_ba = (1 + c_ba) / (n_rep + 1)
    p_mcc = (1 + c_mcc) / (n_rep + 1)
    p_auc = (1 + c_auc) / (n_rep + 1)
    return {
        "dataset": "OpenNeuro sMRI+MEG",
        "N": int(len(y)),
        "BA_ci_lo": float(np.quantile(b_ba, 0.025)),
        "BA_ci_hi": float(np.quantile(b_ba, 0.975)),
        "MCC_ci_lo": float(np.quantile(b_mcc, 0.025)),
        "MCC_ci_hi": float(np.quantile(b_mcc, 0.975)),
        "AUC_ci_lo": float(np.quantile(b_auc, 0.025)),
        "AUC_ci_hi": float(np.quantile(b_auc, 0.975)),
        "p_perm_BA": p_ba,
        "p_perm_MCC": p_mcc,
        "p_perm_AUC": p_auc,
        "p_perm_max": max(p_ba, p_mcc, p_auc),
    }


def bootstrap_and_permutation_abide(
    site_y: dict[str, np.ndarray],
    site_oof: dict[str, np.ndarray],
    sites: list[str],
    n_rep: int = 5000,
    rng_seed: int = 2027,
) -> dict[str, float | int | str]:
    rng = np.random.default_rng(rng_seed)
    weights = np.array([len(site_y[s]) for s in sites], dtype=np.float64)
    weights /= weights.sum()
    site_preds = {s: (site_oof[s] >= 0.5).astype(np.int32) for s in sites}
    idx01 = {s: (np.where(site_y[s] == 0)[0], np.where(site_y[s] == 1)[0]) for s in sites}

    def _agg(yd: dict[str, np.ndarray], idxd: dict[str, np.ndarray] | None = None) -> tuple[float, float, float]:
        tba = tmcc = tauc = 0.0
        for w, s in zip(weights, sites):
            if idxd is None:
                ba, mcc, auc = _fast_ba_mcc_auc_batch(yd[s], site_preds[s], site_oof[s])
            else:
                bi = idxd[s]
                ba, mcc, auc = _fast_ba_mcc_auc_batch(yd[s][bi], site_preds[s][:, bi], site_oof[s][:, bi])
            tba += w * ba
            tmcc += w * mcc
            tauc += w * auc
        return tba, tmcc, tauc

    obs_ba, obs_mcc, obs_auc = _agg(site_y)
    b_ba, b_mcc, b_auc = np.empty(n_rep), np.empty(n_rep), np.empty(n_rep)
    for r in range(n_rep):
        idxd = {
            s: np.concatenate(
                [rng.choice(idx01[s][0], len(idx01[s][0]), True), rng.choice(idx01[s][1], len(idx01[s][1]), True)]
            )
            for s in sites
        }
        b_ba[r], b_mcc[r], b_auc[r] = _agg(site_y, idxd)
    c_ba = c_mcc = c_auc = 0
    for _ in range(n_rep):
        ypd = {s: rng.permutation(site_y[s]) for s in sites}
        ba, mcc, auc = _agg(ypd)
        c_ba += int(ba >= obs_ba)
        c_mcc += int(mcc >= obs_mcc)
        c_auc += int(auc >= obs_auc)
    p_ba = (1 + c_ba) / (n_rep + 1)
    p_mcc = (1 + c_mcc) / (n_rep + 1)
    p_auc = (1 + c_auc) / (n_rep + 1)
    return {
        "dataset": "ABIDE sMRI+rs-fMRI (Site-wise)",
        "N": int(sum(len(site_y[s]) for s in sites)),
        "BA_ci_lo": float(np.quantile(b_ba, 0.025)),
        "BA_ci_hi": float(np.quantile(b_ba, 0.975)),
        "MCC_ci_lo": float(np.quantile(b_mcc, 0.025)),
        "MCC_ci_hi": float(np.quantile(b_mcc, 0.975)),
        "AUC_ci_lo": float(np.quantile(b_auc, 0.025)),
        "AUC_ci_hi": float(np.quantile(b_auc, 0.975)),
        "p_perm_BA": p_ba,
        "p_perm_MCC": p_mcc,
        "p_perm_AUC": p_auc,
        "p_perm_max": max(p_ba, p_mcc, p_auc),
    }
