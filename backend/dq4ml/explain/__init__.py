"""SHAP explanations computed from the actually trained models.

Method per model family:
* linear (Logistic / Linear Regression): exact linear SHAP
* tree   (Decision Tree / Random Forest): exact path-dependent TreeSHAP
* kernel (KNN / SVM): Kernel SHAP, exact enumeration when the number of
  features is small, otherwise sampled coalitions (approximate)

Values are computed on the transformed (scaled / one-hot) inputs and then
summed back to the original features, which is valid because SHAP values are
additive.
"""
import numpy as np

from ..models import MODELS, feature_groups
from .kernelshap import kernel_shap, summarize_background
from .linearshap import explain_linear
from .treeshap import explain_trees, path_operations

# rough multiply-add budgets per explained model (see treeshap.path_operations)
TREE_BUDGET_BROWSER = 3_000_000_000
TREE_BUDGET_SERVER = 60_000_000_000


def _dense(a):
    return a.toarray() if hasattr(a, "toarray") else np.asarray(a, dtype=float)


def tree_cost(model, n_rows):
    ests = list(model.estimators_) if hasattr(model, "estimators_") else [model]
    return path_operations(ests, n_rows)


def tree_rows_allowed(models, n_requested, browser):
    """How many rows can be explained exactly within the compute budget (same for all conditions)."""
    if not browser and _shap_lib() is not None:
        return n_requested
    budget = TREE_BUDGET_BROWSER if browser else TREE_BUDGET_SERVER
    per_row = max(tree_cost(m, 1) for m in models)
    return int(min(n_requested, budget // max(per_row, 1)))


def _shap_lib():
    try:
        import shap  # noqa: F401
        return shap
    except Exception:
        return None


def explain_condition(pipeline, model_name, task_type, X_train, X_explain, num_cols, cat_cols, positive_label,
                      kernel_samples=512, background_k=10, seed=0, browser=False):
    spec = MODELS[model_name]
    family = spec["family"]
    pre = pipeline.named_steps["preprocess"]
    model = pipeline.named_steps["model"]
    Xt_train = _dense(pre.transform(X_train))
    Xt = _dense(pre.transform(X_explain))
    groups, tnames = feature_groups(pipeline, num_cols, cat_cols)
    gnames = list(groups.keys())
    classes = [str(c) for c in getattr(model, "classes_", [])]
    out = {"model_family": family}

    if family == "linear":
        phi, base = explain_linear(model, Xt, Xt_train)
        out["method"] = "Linear SHAP (exact, independent features)"
        out["exact"] = True
        if task_type == "classification":
            out["output_space"] = "log-odds (decision function)"
            fx = np.atleast_2d(model.decision_function(Xt).T).T
        else:
            out["output_space"] = "predicted value"
            fx = model.predict(Xt)[:, None]
        if task_type == "classification" and len(classes) == 2:
            # binary logistic regression explains the log-odds of classes_[1]
            if classes[1] != positive_label:
                phi, base, fx = -phi, -base, -fx
            out_classes = [positive_label]
        else:
            out_classes = classes if task_type == "classification" else ["prediction"]
    elif family == "tree":
        lib = None if browser else _shap_lib()
        if lib is not None:
            vals = lib.TreeExplainer(model, feature_perturbation="tree_path_dependent").shap_values(Xt)
            vals = np.asarray(vals)
            if vals.ndim == 2:
                vals = vals[:, :, None]
            elif vals.ndim == 3 and vals.shape[0] == len(classes) and vals.shape[1] == Xt.shape[0]:
                vals = np.transpose(vals, (1, 2, 0))
            phi = vals
            ev = lib.TreeExplainer(model, feature_perturbation="tree_path_dependent").expected_value
            base = np.atleast_1d(np.asarray(ev, dtype=float))
            out["implementation"] = "shap library (compiled TreeExplainer)"
        else:
            phi, base = explain_trees(model, Xt)
            out["implementation"] = "dq4ml NumPy TreeSHAP (verified against shap.TreeExplainer in the test-suite)"
        out["method"] = "TreeSHAP (exact, path-dependent)"
        out["exact"] = True
        if task_type == "classification":
            out["output_space"] = "class probability"
            fx = model.predict_proba(Xt)
        else:
            out["output_space"] = "predicted value"
            fx = model.predict(Xt)[:, None]
        if task_type == "classification" and len(classes) == 2:
            j = classes.index(positive_label)
            phi, base, fx = phi[:, :, j:j + 1], base[j:j + 1], fx[:, j:j + 1]
            out_classes = [positive_label]
        else:
            out_classes = classes if task_type == "classification" else ["prediction"]
    else:
        if task_type == "classification" and model_name == "svm":
            f = lambda A: np.atleast_2d(model.decision_function(A).T).T  # noqa: E731
            out["output_space"] = "decision function"
            sign = 1.0
            if len(classes) == 2:
                sign = 1.0 if classes[1] == positive_label else -1.0
            fsel = (lambda A: sign * f(A)) if len(classes) == 2 else f
            out_classes = [positive_label] if len(classes) == 2 else classes
        elif task_type == "classification":
            if len(classes) == 2:
                j = classes.index(positive_label)
                fsel = lambda A: model.predict_proba(A)[:, j:j + 1]  # noqa: E731
                out_classes = [positive_label]
            else:
                fsel = model.predict_proba
                out_classes = classes
            out["output_space"] = "class probability"
        else:
            fsel = lambda A: model.predict(A)[:, None]  # noqa: E731
            out_classes = ["prediction"]
            out["output_space"] = "predicted value"
        bg, bw = summarize_background(Xt_train, k=background_k, seed=seed)
        glist = [groups[g] for g in gnames]
        rows, exact_all = [], True
        base = None
        for i in range(Xt.shape[0]):
            phi_g, base, exact = kernel_shap(fsel, Xt[i], bg, bw, glist, budget=kernel_samples, seed=seed + i)
            rows.append(phi_g)
            exact_all = exact_all and exact
        phi_grouped = np.stack(rows)  # (n, M, k)
        fx = fsel(Xt)
        out["method"] = ("Kernel SHAP (exact: all coalitions enumerated)" if exact_all
                         else f"Kernel SHAP (approximate: {kernel_samples} sampled coalitions per row)")
        out["exact"] = bool(exact_all)
        out["background"] = f"{len(bg)}-point k-means summary of the training data"
        return _finish(out, phi_grouped, np.asarray(base), fx, gnames, X_explain, out_classes, grouped=True)

    phi_grouped = np.stack([phi[:, groups[g], :].sum(axis=1) for g in gnames], axis=1)
    return _finish(out, phi_grouped, np.asarray(base), fx, gnames, X_explain, out_classes, grouped=True)


def _finish(out, phi_g, base, fx, gnames, X_explain, out_classes, grouped=True):
    # local accuracy check: base + sum(phi) should reproduce the model output
    recon = base[None, :] + phi_g.sum(axis=1)
    out["additivity_max_error"] = float(np.max(np.abs(recon - fx))) if fx is not None else None
    mean_abs = np.abs(phi_g).mean(axis=(0, 2))  # average over rows and output classes
    order = np.argsort(-mean_abs)
    out["features"] = [gnames[i] for i in order]
    out["mean_abs_shap"] = {gnames[i]: float(mean_abs[i]) for i in order}
    out["base_value"] = [float(b) for b in base]
    out["output_classes"] = out_classes
    out["n_rows"] = int(phi_g.shape[0])
    if len(out_classes) > 1:
        out["aggregation"] = "mean |SHAP| averaged over rows and over the per-class outputs"
    # beeswarm data for the top features (first output column)
    top = [gnames[i] for i in order[:12]]
    beeswarm = []
    for name in top:
        j = gnames.index(name)
        col = X_explain[name]
        if col.dtype == object:
            fv = col.astype(str).tolist()
            norm = None
        else:
            v = col.to_numpy(dtype=float)
            lo, hi = np.nanmin(v), np.nanmax(v)
            norm = ((v - lo) / (hi - lo)).round(4).tolist() if hi > lo else [0.5] * len(v)
            fv = v.round(6).tolist()
        beeswarm.append({"feature": name, "shap": phi_g[:, j, 0].round(6).tolist(), "value": fv, "value_norm": norm})
    out["beeswarm"] = beeswarm
    out["skipped"] = False
    return out
