"""Evaluation metrics computed from real predictions on the clean test partition."""
import warnings

import numpy as np
from sklearn import metrics as skm

CLASSIFICATION_METRICS = {
    "accuracy": {"label": "Accuracy", "higher_is_better": True},
    "balanced_accuracy": {"label": "Balanced accuracy", "higher_is_better": True},
    "precision": {"label": "Precision", "higher_is_better": True},
    "recall": {"label": "Recall", "higher_is_better": True},
    "f1": {"label": "F1-score", "higher_is_better": True},
    "roc_auc": {"label": "ROC-AUC", "higher_is_better": True},
}
REGRESSION_METRICS = {
    "mae": {"label": "MAE", "higher_is_better": False},
    "mse": {"label": "MSE", "higher_is_better": False},
    "rmse": {"label": "RMSE", "higher_is_better": False},
    "r2": {"label": "R\u00b2", "higher_is_better": True},
}


def metric_info(task_type):
    return CLASSIFICATION_METRICS if task_type == "classification" else REGRESSION_METRICS


def default_primary(task_type):
    return "f1" if task_type == "classification" else "rmse"


def score_outputs(model, Xt):
    """Continuous scores for ROC-AUC (probabilities when available, else decision values)."""
    if hasattr(model, "predict_proba"):
        try:
            return model.predict_proba(Xt), "probability"
        except Exception:
            pass
    if hasattr(model, "decision_function"):
        return model.decision_function(Xt), "decision_function"
    return None, None


def classification_metrics(y_true, y_pred, scores, classes, positive_label, model_classes):
    y_true = np.asarray(y_true).astype(str)
    y_pred = np.asarray(y_pred).astype(str)
    binary = len(classes) == 2
    notes = []
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out["accuracy"] = float(skm.accuracy_score(y_true, y_pred))
        out["balanced_accuracy"] = float(skm.balanced_accuracy_score(y_true, y_pred))
        if binary:
            kw = {"average": "binary", "pos_label": positive_label}
            averaging = f"binary, positive class = '{positive_label}'"
        else:
            kw = {"average": "macro", "labels": classes}
            averaging = "macro average over classes"
        out["precision"] = float(skm.precision_score(y_true, y_pred, zero_division=0, **kw))
        out["recall"] = float(skm.recall_score(y_true, y_pred, zero_division=0, **kw))
        out["f1"] = float(skm.f1_score(y_true, y_pred, zero_division=0, **kw))
    pred_classes = sorted(set(y_pred))
    if len(pred_classes) == 1:
        notes.append(f"The model predicted only class '{pred_classes[0]}' for every test row; precision for the other class(es) is undefined and reported as 0.")
    if binary and positive_label not in set(y_pred):
        notes.append(f"No test row was predicted as the positive class '{positive_label}', so precision is undefined (reported as 0).")

    out["roc_auc"] = None
    roc = None
    if scores is not None:
        try:
            mc = [str(c) for c in model_classes]
            if binary:
                s = scores[:, mc.index(positive_label)] if scores.ndim == 2 else (scores if mc[1] == positive_label else -scores)
                if len(set(y_true)) == 2:
                    out["roc_auc"] = float(skm.roc_auc_score(y_true == positive_label, s))
                    fpr, tpr, _ = skm.roc_curve(y_true == positive_label, s)
                    if len(fpr) > 120:
                        keep = np.unique(np.linspace(0, len(fpr) - 1, 120).astype(int))
                        fpr, tpr = fpr[keep], tpr[keep]
                    roc = {"fpr": fpr.round(5).tolist(), "tpr": tpr.round(5).tolist()}
            elif scores.ndim == 2 and scores.shape[1] == len(mc):
                # one-vs-rest macro AUC, needs probabilities that sum to one
                order = [mc.index(c) for c in classes if c in mc]
                if len(order) == len(classes) and set(y_true) == set(classes):
                    P = scores[:, order]
                    if np.allclose(P.sum(axis=1), 1.0, atol=1e-6):
                        out["roc_auc"] = float(skm.roc_auc_score(y_true, P, multi_class="ovr", average="macro", labels=classes))
        except ValueError as e:
            notes.append(f"ROC-AUC could not be computed: {e}")
    if out["roc_auc"] is None:
        notes.append("ROC-AUC is not available for this model/target combination (no usable probability scores or a class is absent from the test set).")

    cm = skm.confusion_matrix(y_true, y_pred, labels=classes)
    per_class = []
    p, r, f, s = skm.precision_recall_fscore_support(y_true, y_pred, labels=classes, zero_division=0)
    for i, c in enumerate(classes):
        per_class.append({"label": c, "precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])})
    return {
        "metrics": out,
        "averaging": averaging,
        "confusion_matrix": {"labels": classes, "matrix": cm.astype(int).tolist()},
        "per_class": per_class,
        "roc_curve": roc,
        "notes": notes,
    }


def regression_metrics(y_true, y_pred, max_points=250, seed=0):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mse = float(skm.mean_squared_error(y_true, y_pred))
    out = {
        "mae": float(skm.mean_absolute_error(y_true, y_pred)),
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "r2": float(skm.r2_score(y_true, y_pred)) if len(y_true) > 1 and np.var(y_true) > 0 else None,
    }
    abs_err = np.abs(y_true - y_pred)
    n = len(y_true)
    idx = np.arange(n) if n <= max_points else np.sort(np.random.default_rng(seed).choice(n, max_points, replace=False))
    return {
        "metrics": out,
        "abs_error_quantiles": {q: float(np.quantile(abs_err, v)) for q, v in [("p50", 0.5), ("p90", 0.9), ("p99", 0.99), ("max", 1.0)]},
        "scatter": {"y_true": y_true[idx].round(6).tolist(), "y_pred": y_pred[idx].round(6).tolist()},
        "notes": [] if out["r2"] is not None else ["R\u00b2 is undefined because the test target has zero variance."],
    }
