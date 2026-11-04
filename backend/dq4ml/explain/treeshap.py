"""Exact path-dependent TreeSHAP for scikit-learn trees, in NumPy.

Pyodide (the in-browser Python) has no `shap` wheel, so this project has its
own implementation. It computes exactly the values of shap.TreeExplainer with
feature_perturbation="tree_path_dependent" (Lundberg et al., 2020); the
test-suite checks this against the shap library.

How it works. For one leaf with value v whose path splits on the distinct
features F (d of them), the path-dependent expectation given a coalition S is

    v * prod_{j in F} ( o_j if j in S else z_j )

where o_j = 1 if the row satisfies every split on feature j along the path and
z_j is the product of the cover ratios of those splits. The Shapley value of
feature i in this small game is

    v * (o_i - z_i) * sum_k w(k, d) * e_k(i),   w(k, d) = k! (d-k-1)! / d!

with e_k(i) the coefficient of t^k in prod_{j != i} (z_j + o_j t). Features not
on the path are null players and get nothing. Summing over leaves (and
averaging over the trees of a forest) gives the model's SHAP values.

Leaves of all trees are grouped by d and processed together, so the Python
loop runs over polynomial degrees only and the heavy lifting is NumPy array
arithmetic (vectorised over leaves and rows).
"""
import math

import numpy as np


def _leaf_paths(tree):
    """Yield (leaf_node, {feature: [lo, hi, z]}) for every leaf of a fitted sklearn tree."""
    left, right = tree.children_left, tree.children_right
    feature, threshold = tree.feature, tree.threshold
    cover = tree.weighted_n_node_samples.astype(float)
    stack = [(0, {})]
    while stack:
        node, path = stack.pop()
        if left[node] == -1:
            yield node, path
            continue
        f, t = int(feature[node]), float(threshold[node])
        for child, is_left in ((left[node], True), (right[node], False)):
            p = dict(path)
            lo, hi, z = p.get(f, (-np.inf, np.inf, 1.0))
            if is_left:
                hi = min(hi, t)
            else:
                lo = max(lo, t)
            p[f] = (lo, hi, z * cover[child] / cover[node])
            stack.append((child, p))


def node_values(estimator):
    """Per-node outputs: class probabilities (classifier) or mean value (regressor)."""
    v = np.asarray(estimator.tree_.value, dtype=float)
    v = v[:, 0, :] if v.ndim == 3 else v
    if hasattr(estimator, "classes_"):
        s = v.sum(axis=1, keepdims=True)
        s[s == 0] = 1.0
        v = v / s
    return v


def _collect(estimators):
    groups = {}
    expected = 0.0
    T = len(estimators)
    for est in estimators:
        tree = est.tree_
        vals = node_values(est)
        cover = tree.weighted_n_node_samples.astype(float)
        leaves = np.flatnonzero(tree.children_left == -1)
        expected = expected + (vals[leaves] * (cover[leaves] / cover[leaves].sum())[:, None]).sum(axis=0) / T
        for leaf, path in _leaf_paths(tree):
            d = len(path)
            g = groups.setdefault(d, {"f": [], "lo": [], "hi": [], "z": [], "v": []})
            feats = sorted(path)
            g["f"].append(feats)
            g["lo"].append([path[f][0] for f in feats])
            g["hi"].append([path[f][1] for f in feats])
            g["z"].append([path[f][2] for f in feats])
            g["v"].append(vals[leaf] / T)
    return groups, np.asarray(expected, dtype=float)


def path_operations(estimators, n_rows):
    """Rough cost (multiply-adds) of explaining n_rows, used to keep the browser responsive."""
    total = 0
    for est in estimators:
        tree = est.tree_
        depth = min(int(tree.max_depth), tree.n_features)
        total += int((tree.children_left == -1).sum()) * (depth + 1) ** 2
    return total * n_rows


def explain_trees(model, X, chunk_elems=4_000_000):
    """Exact TreeSHAP for DecisionTree*/RandomForest* models.

    X is the (n, p) model input. Returns phi of shape (n, p, k) and the expected value (k,).
    """
    estimators = list(model.estimators_) if hasattr(model, "estimators_") else [model]
    # sklearn compares float32-cast inputs against the thresholds; do the same
    X = np.asarray(X, dtype=np.float32).astype(np.float64)
    n, p = X.shape
    groups, expected = _collect(estimators)
    k = expected.shape[0]
    phi = np.zeros((p, n, k))
    for d, g in groups.items():
        if d == 0:
            continue
        F = np.asarray(g["f"], dtype=np.int64)
        LO, HI, Z = (np.asarray(g[key], dtype=float) for key in ("lo", "hi", "z"))
        V = np.asarray(g["v"], dtype=float)
        w = np.array([math.factorial(j) * math.factorial(d - j - 1) / math.factorial(d) for j in range(d)])
        step = max(1, chunk_elems // max(1, d * d * n))
        for s in range(0, len(F), step):
            f, lo, hi, z, v = F[s:s + step], LO[s:s + step], HI[s:s + step], Z[s:s + step], V[s:s + step]
            L = len(f)
            xv = X[:, f]                                              # (n, L, d)
            O = ((xv > lo[None]) & (xv <= hi[None])).astype(float).transpose(1, 2, 0)   # (L, d, n)
            # full polynomial prod_j (z_j + o_j t), coefficients (L, d+1, n)
            P = np.zeros((L, d + 1, n))
            P[:, 0, :] = 1.0
            for j in range(d):
                zj = z[:, j][:, None, None]
                oj = O[:, j][:, None, :]
                newP = P * zj
                newP[:, 1:j + 2, :] += oj * P[:, 0:j + 1, :]
                P = newP
            # divide out each feature's own factor (z_i + o_i t) and take the Shapley-weighted sum.
            # o_i = 0: the factor is the constant z_i, so q_k = p_k / z_i.
            # o_i = 1: divide by (z_i + t) from the top coefficient down, which is numerically stable.
            zz = z[:, :, None]                                        # (L, d, 1)
            S0 = (P[:, :d, :] * w[None, :, None]).sum(axis=1)
            S_off = S0[:, None, :] / zz                               # (L, d, n) case o_i = 0
            q = np.broadcast_to(P[:, d, :][:, None, :], (L, d, n)).copy()   # q_{d-1}
            S_on = w[d - 1] * q
            for kk in range(d - 1, 0, -1):
                q = P[:, kk, :][:, None, :] - zz * q                  # q_{kk-1}
                S_on += w[kk - 1] * q
            S = np.where(O > 0, S_on, S_off)
            C = (O - zz) * S                                          # (L, d, n)
            flat_f = f.reshape(-1)
            Cf = C.reshape(L * d, n)
            Vf = np.repeat(v, d, axis=0)                              # (L*d, k)
            order = np.argsort(flat_f, kind="stable")
            ff = flat_f[order]
            starts = np.flatnonzero(np.r_[True, ff[1:] != ff[:-1]])
            feats = ff[starts]
            for c in range(k):
                contrib = Cf[order] * Vf[order, c][:, None]
                phi[feats, :, c] += np.add.reduceat(contrib, starts, axis=0)
    return phi.transpose(1, 0, 2), expected
