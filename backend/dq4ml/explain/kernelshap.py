"""Kernel SHAP (Lundberg & Lee, 2017) over groups of input columns.

Independent implementation. When the number of feature groups M is small
(2^M - 2 coalitions fit the budget) every coalition is enumerated and the
result is the exact Shapley value with respect to the background
distribution. Otherwise coalitions are sampled (paired with their complements)
and the values are an approximation; the report says which happened.
"""
import itertools
import math

import numpy as np


def _kernel_weight(M, s):
    return (M - 1) / (math.comb(M, s) * s * (M - s))


def _coalitions(M, budget, rng):
    total = 2 ** M - 2
    if total <= budget:
        Z = np.array([[int(b) for b in format(i, f"0{M}b")] for i in range(1, 2 ** M - 1)], dtype=float)
        w = np.array([_kernel_weight(M, int(z.sum())) for z in Z])
        return Z, w, True
    # sample subset sizes proportionally to the total kernel weight of each size
    sizes = np.arange(1, M)
    size_w = np.array([(M - 1) / (s * (M - s)) for s in sizes])
    size_w = size_w / size_w.sum()
    rows = []
    while len(rows) < budget:
        s = rng.choice(sizes, p=size_w)
        on = rng.choice(M, size=s, replace=False)
        z = np.zeros(M)
        z[on] = 1
        rows.append(z)
        rows.append(1 - z)
    Z = np.array(rows[:budget])
    # with size-proportional sampling each sample gets equal weight
    w = np.ones(len(Z))
    return Z, w, False


def kernel_shap(f, x, background, bg_weights, groups, budget=2048, seed=0):
    """Shapley values of f at x (1-D transformed row) for each column group.

    f          : callable (m, p) -> (m, k)
    background : (b, p) summary of the training data, bg_weights sum to 1
    groups     : list of index lists, one per feature group
    """
    rng = np.random.default_rng(seed)
    M = len(groups)
    fx = f(x[None, :])[0]
    fnull = (f(background) * bg_weights[:, None]).sum(axis=0)
    k = fx.shape[0]
    if M == 1:
        return (fx - fnull)[None, :], fnull, True
    Z, w, exact = _coalitions(M, budget, rng)
    b = background.shape[0]
    synth = np.repeat(background[None, :, :], len(Z), axis=0)       # (S, b, p)
    for g, cols in enumerate(groups):
        on = Z[:, g] == 1
        if on.any():
            synth[np.ix_(on, np.arange(b), cols)] = x[cols]
    ey = (f(synth.reshape(-1, synth.shape[2])).reshape(len(Z), b, k) * bg_weights[None, :, None]).sum(axis=1)  # (S, k)
    # constrained weighted least squares: eliminate the last group using sum(phi) = fx - fnull
    phi = np.zeros((M, k))
    Zl = Z[:, -1:]
    A = Z[:, :-1] - Zl
    for j in range(k):
        yj = ey[:, j] - fnull[j] - Zl[:, 0] * (fx[j] - fnull[j])
        Aw = A * w[:, None]
        sol, *_ = np.linalg.lstsq(Aw.T @ A, Aw.T @ yj, rcond=None)
        phi[:-1, j] = sol
        phi[-1, j] = (fx[j] - fnull[j]) - sol.sum()
    return phi, fnull, exact


def summarize_background(Xt, k=10, seed=0):
    """Weighted k-means summary of the background data (like shap.kmeans)."""
    n = Xt.shape[0]
    if n <= k:
        return Xt.copy(), np.full(n, 1.0 / n)
    from sklearn.cluster import KMeans
    km = KMeans(n_clusters=k, n_init=3, random_state=seed).fit(Xt)
    counts = np.bincount(km.labels_, minlength=k).astype(float)
    centers = km.cluster_centers_.copy()
    # snap every coordinate to the closest value that actually occurs in that column
    for j in range(Xt.shape[1]):
        vals = np.unique(Xt[:, j])
        pos = np.clip(np.searchsorted(vals, centers[:, j]), 1, len(vals) - 1) if len(vals) > 1 else np.zeros(k, dtype=int)
        if len(vals) > 1:
            lo, hi = vals[pos - 1], vals[pos]
            centers[:, j] = np.where(np.abs(centers[:, j] - lo) <= np.abs(hi - centers[:, j]), lo, hi)
        else:
            centers[:, j] = vals[0]
    return centers, counts / counts.sum()
