"""Numpy/sklearn metrics shared by all scripts (no torch needed)."""
import numpy as np
from scipy.ndimage import label as cc_label
from sklearn.metrics import roc_auc_score


def topk_scores(err_map, fractions=(0.01, 0.05, 0.10)):
    """err_map: 2-D residual map (channel-averaged). Returns dict of scores."""
    flat = np.sort(err_map.ravel())
    out = {"mse": float(flat.mean())}
    for f in fractions:
        k = max(1, int(np.ceil(flat.size * f)))
        out[f"top{int(round(f * 100))}"] = float(flat[-k:].mean())
    return out


def stratified_bootstrap_ci(labels, scores, reps=500, seed=42):
    labels = np.asarray(labels); scores = np.asarray(scores)
    rng = np.random.default_rng(seed)
    good, bad = np.flatnonzero(labels == 0), np.flatnonzero(labels == 1)
    vals = []
    for _ in range(reps):
        idx = np.concatenate([rng.choice(good, len(good)), rng.choice(bad, len(bad))])
        vals.append(roc_auc_score(labels[idx], scores[idx]))
    return tuple(np.quantile(vals, [0.025, 0.975]))


def paired_bootstrap_diff(labels, s_a, s_b, reps=1000, seed=42):
    """95% CI of AUROC(a) - AUROC(b) on the SAME test images (paired)."""
    labels = np.asarray(labels); s_a = np.asarray(s_a); s_b = np.asarray(s_b)
    rng = np.random.default_rng(seed)
    good, bad = np.flatnonzero(labels == 0), np.flatnonzero(labels == 1)
    diffs = []
    for _ in range(reps):
        idx = np.concatenate([rng.choice(good, len(good)), rng.choice(bad, len(bad))])
        diffs.append(roc_auc_score(labels[idx], s_a[idx]) - roc_auc_score(labels[idx], s_b[idx]))
    return tuple(np.quantile(diffs, [0.025, 0.975]))


def aupro(score_maps, masks, fpr_max=0.3, n_thr=151):
    """Approximate AUPRO. score_maps/masks: lists of 2-D arrays (same shapes).

    Thresholds are quantiles of the scores of non-defect pixels, so the FPR
    grid spans [0, fpr_max].  NOT the official MVTec benchmark implementation.
    """
    scores, rids, offset = [], [], 0
    for m, s in zip(masks, score_maps):
        reg, n = cc_label(m > 0, structure=np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]]))
        reg = reg.astype(np.int64)
        reg[reg > 0] += offset
        offset += n
        rids.append(reg.ravel()); scores.append(s.ravel())
    scores = np.concatenate(scores); rids = np.concatenate(rids)
    if offset == 0:
        raise ValueError("no defect regions")
    sizes = np.bincount(rids, minlength=offset + 1)[1:].astype(float)
    normal = scores[rids == 0]
    thr = np.concatenate([[np.inf], np.quantile(normal, np.linspace(1.0, 1.0 - fpr_max, n_thr))])
    fprs, pros = [], []
    for t in thr:
        det = scores > t
        fprs.append(det[rids == 0].mean())
        hit = np.bincount(rids[det & (rids > 0)], minlength=offset + 1)[1:]
        pros.append(np.mean(hit / sizes))
    fprs, pros = np.asarray(fprs), np.asarray(pros)
    o = np.argsort(fprs)
    fprs, pros = fprs[o], pros[o]
    keep = fprs <= fpr_max
    f, p = fprs[keep], pros[keep]
    return float(np.trapezoid(p, f) / fpr_max)


def auroc_by_group(labels, scores, groups):
    """Per-group AUROC; groups with a single class return NaN."""
    labels = np.asarray(labels); scores = np.asarray(scores); groups = np.asarray(groups)
    out = {}
    for g in sorted(set(groups)):
        m = groups == g
        out[g] = (float(roc_auc_score(labels[m], scores[m])) if len(set(labels[m])) == 2 else float("nan"),
                  int(m.sum()), int((labels[m] == 1).sum()))
    return out
