"""SHAP values come from the real models: the NumPy implementations used by the
browser engine are checked against the shap library."""
import numpy as np
import pytest
import shap
from sklearn.datasets import load_breast_cancer, load_diabetes, load_iris
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from dq4ml.explain.kernelshap import kernel_shap
from dq4ml.explain.linearshap import explain_linear
from dq4ml.explain.treeshap import explain_trees

from .conftest import base_cfg


def _ref_tree(model, X):
    v = np.asarray(shap.TreeExplainer(model, feature_perturbation="tree_path_dependent").shap_values(X))
    return v if v.ndim == 3 else v[:, :, None]


@pytest.mark.parametrize("model", [
    DecisionTreeClassifier(random_state=0),
    RandomForestClassifier(n_estimators=30, random_state=0),
    RandomForestClassifier(n_estimators=10, max_depth=4, random_state=0),
])
def test_treeshap_matches_shap_binary(model):
    X, y = load_breast_cancer(return_X_y=True)
    model.fit(X[:400], y[:400])
    phi, ev = explain_trees(model, X[400:460])
    assert np.abs(phi - _ref_tree(model, X[400:460])).max() < 1e-8
    assert np.abs(phi.sum(axis=1) + ev - model.predict_proba(X[400:460])).max() < 1e-8


def test_treeshap_matches_shap_multiclass_and_regression():
    X, y = load_iris(return_X_y=True)
    m = RandomForestClassifier(n_estimators=20, random_state=1).fit(X, y)
    phi, _ = explain_trees(m, X[::5])
    assert np.abs(phi - _ref_tree(m, X[::5])).max() < 1e-8
    Xd, yd = load_diabetes(return_X_y=True)
    for r in (DecisionTreeRegressor(max_depth=8, random_state=0), RandomForestRegressor(n_estimators=15, random_state=0)):
        r.fit(Xd[:350], yd[:350])
        phi, ev = explain_trees(r, Xd[350:])
        assert np.abs(phi[:, :, 0] - _ref_tree(r, Xd[350:])[:, :, 0]).max() < 1e-6
        assert np.abs(phi[:, :, 0].sum(1) + ev[0] - r.predict(Xd[350:])).max() < 1e-6


def test_linear_shap_matches_shap():
    X, y = load_diabetes(return_X_y=True)
    m = LinearRegression().fit(X, y)
    phi, ev = explain_linear(m, X[:20], X)
    ref = shap.LinearExplainer(m, shap.maskers.Independent(X, max_samples=len(X))).shap_values(X[:20])
    assert np.abs(phi[:, :, 0] - ref).max() < 1e-6
    Xb, yb = load_breast_cancer(return_X_y=True)
    Xb = (Xb - Xb.mean(0)) / Xb.std(0)
    lr = LogisticRegression(max_iter=2000).fit(Xb, yb)
    phi, ev = explain_linear(lr, Xb[:10], Xb)
    assert np.abs(phi[:, :, 0].sum(1) + ev[0] - lr.decision_function(Xb[:10])).max() < 1e-8


def test_kernel_shap_exact_enumeration_matches_shap():
    X, y = load_iris(return_X_y=True)
    m = KNeighborsClassifier(5).fit(X, y)
    bg = X[::15]
    w = np.full(len(bg), 1 / len(bg))
    f = lambda A: m.predict_proba(A)  # noqa: E731
    x = X[3]
    phi, base, exact = kernel_shap(f, x, bg, w, [[0], [1], [2], [3]], budget=2048)
    assert exact
    ref = np.asarray(shap.KernelExplainer(f, bg).shap_values(x[None, :], nsamples=2 ** 4, silent=True))
    ref = ref[0] if ref.ndim == 3 and ref.shape[0] == 1 else np.transpose(ref, (1, 2, 0))[0]
    assert np.abs(phi - ref).max() < 1e-6
    assert np.abs(phi.sum(0) + base - f(x[None, :])[0]).max() < 1e-9


@pytest.mark.parametrize("model", ["logistic_regression", "random_forest", "knn", "svm", "decision_tree"])
def test_experiment_shap_is_additive(service, cls_dataset, model):
    cfg = base_cfg(cls_dataset["id"], model={"name": model}, explain={"enabled": True, "rows": 15, "kernel_samples": 256})
    sh = service.run("ws", cfg)["result"]["shap"]
    assert sh["rows_explained"] == 15
    for cond in ("baseline", "corrupted", "remediated"):
        c = sh["conditions"][cond]
        assert not c["skipped"]
        assert c["additivity_max_error"] < 1e-6
        assert set(c["mean_abs_shap"]) == {"x1", "x2", "x3", "color"}
