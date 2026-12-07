"""cellsimbench_cxp -- calibration metrics for CxP, feature-space agnostic.

Adapted from Shift Bioscience's Perturbation-Models-Outperform-Baselines
(MIT licence, (c) 2025 Shift Bioscience), commit 15361aec8392fb45a75c8c9da88ca5e6510fca97,
accompanying Miller et al., Nat Biotechnol 2026, doi 10.1038/s41587-026-03307-w.

Every function here takes plain arrays and is agnostic to whether a feature is a gene or a
CollecTRI regulon. verify_against_reference() checks the primitives numerically against the
vendored implementation.

Deviations from the reference are marked DEVIATION in the docstrings.
"""
from __future__ import annotations
import numpy as np

EPS = 1e-8

# ---------------------------------------------------------------- primitives
def mse(x1, x2):  return float(np.mean((np.asarray(x1) - np.asarray(x2)) ** 2))
def mae(x1, x2):  return float(np.mean(np.abs(np.asarray(x1) - np.asarray(x2))))

def wmse(x1, x2, w):
    """Weighted MSE. Weights are normalised to sum to 1, so this is a weighted MEAN --
    directly comparable across feature spaces of different dimensionality."""
    w = np.asarray(w, float); s = w.sum()
    if s <= 0: return float("nan")
    return float(np.sum((w / s) * (np.asarray(x1) - np.asarray(x2)) ** 2))

def wmae(x1, x2, w):
    w = np.asarray(w, float); s = w.sum()
    if s <= 0: return float("nan")
    return float(np.sum((w / s) * np.abs(np.asarray(x1) - np.asarray(x2))))

def pearson(x1, x2):
    x1, x2 = np.asarray(x1, float), np.asarray(x2, float)
    if x1.std() < EPS or x2.std() < EPS: return float("nan")
    return float(np.corrcoef(x1, x2)[0, 1])

def r2_on_deltas(dt, dp, w=None):
    """R2 on deltas, CLIPPED AT -1.0.
    The clip is in the reference implementation (data_manager.r2_score_on_deltas,
    comment: 'Clip to -1 to avoid unrestricted negative R2') but is not stated in the
    paper. It is consequential: DRF is a ratio of metric differences, so bounding how bad
    a predictor can score compresses the denominator. Replicated for comparability."""
    from sklearn.metrics import r2_score
    dt, dp = np.asarray(dt, float), np.asarray(dp, float)
    if dt.shape != dp.shape or dt.size < 2: return float("nan")
    if w is not None and np.sum(w) != 0:
        return float(max(r2_score(dt, dp, sample_weight=np.asarray(w, float)), -1.0))
    return float(max(r2_score(dt, dp), -1.0))

# ------------------------------------------------------------------ weights
def deg_weights(scores):
    """Reference recipe, from DataManager._precompute_deg_weights:
    abs -> min-max to [0,1] -> SQUARE. The squaring is not stated in the paper text but is
    present in the released code and materially sharpens the weighting."""
    s = np.abs(np.asarray(scores, float))
    s = np.nan_to_num(s, nan=0.0)
    lo, hi = s.min(), s.max()
    if hi - lo < EPS: return np.zeros_like(s)
    w = (s - lo) / (hi - lo)
    return np.nan_to_num(w, nan=0.0) ** 2

def interpolation_alpha(pvals_adj):
    """alpha = 1 - p_adj, NaN -> 0 (reference: data/add_interpolated_baseline.py)."""
    a = 1.0 - np.asarray(pvals_adj, float)
    return np.clip(np.nan_to_num(a, nan=0.0), 0.0, 1.0)

def interpolated_duplicate(tech_dup, mean_baseline, alpha):
    a = np.asarray(alpha, float)
    return a * np.asarray(tech_dup, float) + (1.0 - a) * np.asarray(mean_baseline, float)

# ------------------------------------------------------------ sign agreement
def sign_agreement(pred_delta, true_delta, frac=1.0):
    """This project's own metric, NOT among the reference's 18. Top-k by DESCENDING
    |true_delta|, k = max(4, round(frac*n)), agreement = mean(sign(true)==sign(pred))."""
    t, p = np.asarray(true_delta, float), np.asarray(pred_delta, float)
    k = max(4, int(round(frac * t.size)))
    sel = np.argsort(-np.abs(t))[:k]
    return float((np.sign(t[sel]) == np.sign(p[sel])).mean())

# --------------------------------------------------------------- retrieval
def nir(pred_matrix, truth_matrix, order=2):
    """Normalized inverse rank. For each condition, rank the distance from its prediction to
    its own ground truth against the distances to every other condition's ground truth.
    order=2 -> NIR (Euclidean, reference default); order=1 -> PDS (Manhattan)."""
    P, T = np.asarray(pred_matrix, float), np.asarray(truth_matrix, float)
    n = P.shape[0]
    if n < 2: return np.full(n, np.nan)
    out = np.empty(n)
    for i in range(n):
        d = np.linalg.norm(T - P[i], ord=order, axis=1)
        rank = int((d < d[i]).sum())            # 0 = perfect retrieval
        out[i] = 1.0 - rank / (n - 1)
    return out

def pds(pred_matrix, truth_matrix):
    return nir(pred_matrix, truth_matrix, order=1)

# --------------------------------------------------------------------- DRF
def drf(metric_fn, y_true, y_pos, y_neg, higher_is_better):
    """Dynamic range fraction, reference eq. 7:
        DRF = ( m(y_pos) - m(y_neg) ) / ( m(y_true) - m(y_neg) + eps )
    y_true is the ground-truth half, which scores perfectly (MSE 0, Pearson 1).
    Sign convention is handled by the ratio itself: for a lower-is-better metric both
    numerator and denominator are negative, so DRF stays positive when the positive control
    beats the negative control. higher_is_better is kept for callers that want to assert it."""
    m_pos, m_neg, m_true = metric_fn(y_pos), metric_fn(y_neg), metric_fn(y_true)
    den = (m_true - m_neg)
    den = den + (EPS if den >= 0 else -EPS)
    return float((m_pos - m_neg) / den)

# ------------------------------------------------------------ verification
def verify_against_reference(repo_core: str, n=64, seed=0):
    """Numerically check our primitives against the vendored implementation."""
    import importlib.util, sys, os
    rng = np.random.default_rng(seed)
    a, b = rng.normal(size=n), rng.normal(size=n)
    w = np.abs(rng.normal(size=n))
    spec = importlib.util.spec_from_file_location("ref_dm", os.path.join(repo_core, "data_manager.py"))
    mod = importlib.util.module_from_spec(spec); sys.modules["ref_dm"] = mod
    spec.loader.exec_module(mod)
    checks = {
        "mse":  (mse(a, b),  mod.mse(a, b)),
        "mae":  (mae(a, b),  mod.mae(a, b)),
        "wmse": (wmse(a, b, w), mod.wmse(a, b, w)),
        "wmae": (wmae(a, b, w), mod.wmae(a, b, w)),
        "pearson": (pearson(a, b), mod.pearson(a, b)),
        "r2_delta": (r2_on_deltas(a, b), mod.r2_score_on_deltas(a, b)),
    }
    report = {k: {"ours": v[0], "reference": v[1], "match": bool(np.isclose(v[0], v[1], atol=1e-12))}
              for k, v in checks.items()}
    return report
