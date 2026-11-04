"""Model registry: the machine learning algorithms and their tunable hyperparameters."""
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from .errors import DQError

MODELS = {
    # ---------------- classification
    "logistic_regression": {
        "label": "Logistic Regression", "task": "classification", "scale": True, "family": "linear",
        "params": {
            "C": {"type": "float", "default": 1.0, "min": 0.0001, "max": 1000, "help": "Inverse regularisation strength"},
            "max_iter": {"type": "int", "default": 1000, "min": 100, "max": 10000},
        },
    },
    "decision_tree": {
        "label": "Decision Tree", "task": "classification", "scale": False, "family": "tree",
        "params": {
            "max_depth": {"type": "int_or_none", "default": None, "min": 1, "max": 50},
            "min_samples_leaf": {"type": "int", "default": 1, "min": 1, "max": 100},
            "criterion": {"type": "choice", "default": "gini", "choices": ["gini", "entropy"]},
        },
    },
    "random_forest": {
        "label": "Random Forest", "task": "classification", "scale": False, "family": "tree",
        "params": {
            "n_estimators": {"type": "int", "default": 100, "min": 10, "max": 300},
            "max_depth": {"type": "int_or_none", "default": None, "min": 1, "max": 50},
            "min_samples_leaf": {"type": "int", "default": 1, "min": 1, "max": 100},
        },
    },
    "knn": {
        "label": "K-Nearest Neighbors", "task": "classification", "scale": True, "family": "kernel",
        "params": {
            "n_neighbors": {"type": "int", "default": 5, "min": 1, "max": 50},
            "weights": {"type": "choice", "default": "uniform", "choices": ["uniform", "distance"]},
        },
    },
    "svm": {
        "label": "Support Vector Machine", "task": "classification", "scale": True, "family": "kernel",
        "params": {
            "C": {"type": "float", "default": 1.0, "min": 0.001, "max": 1000},
            "kernel": {"type": "choice", "default": "rbf", "choices": ["rbf", "linear"]},
        },
    },
    # ---------------- regression
    "linear_regression": {
        "label": "Linear Regression", "task": "regression", "scale": True, "family": "linear", "params": {},
    },
    "decision_tree_regressor": {
        "label": "Decision Tree Regressor", "task": "regression", "scale": False, "family": "tree",
        "params": {
            "max_depth": {"type": "int_or_none", "default": None, "min": 1, "max": 50},
            "min_samples_leaf": {"type": "int", "default": 1, "min": 1, "max": 100},
        },
    },
    "random_forest_regressor": {
        "label": "Random Forest Regressor", "task": "regression", "scale": False, "family": "tree",
        "params": {
            "n_estimators": {"type": "int", "default": 100, "min": 10, "max": 300},
            "max_depth": {"type": "int_or_none", "default": None, "min": 1, "max": 50},
            "min_samples_leaf": {"type": "int", "default": 1, "min": 1, "max": 100},
        },
    },
    "knn_regressor": {
        "label": "K-Nearest Neighbors Regressor", "task": "regression", "scale": True, "family": "kernel",
        "params": {
            "n_neighbors": {"type": "int", "default": 5, "min": 1, "max": 50},
            "weights": {"type": "choice", "default": "uniform", "choices": ["uniform", "distance"]},
        },
    },
}


def validate_params(name: str, params: dict | None) -> dict:
    spec = MODELS.get(name)
    if spec is None:
        raise DQError(f"Unknown model '{name}'.", code="bad_model")
    params = dict(params or {})
    unknown = set(params) - set(spec["params"])
    if unknown:
        raise DQError(f"Unknown hyperparameter(s) for {spec['label']}: {', '.join(sorted(unknown))}.", code="bad_param")
    out = {}
    for pname, p in spec["params"].items():
        v = params.get(pname, p["default"])
        t = p["type"]
        if t == "choice":
            if v not in p["choices"]:
                raise DQError(f"{pname} must be one of {', '.join(p['choices'])}.", code="bad_param")
        elif v is None and t == "int_or_none":
            pass
        else:
            try:
                v = float(v) if t == "float" else int(v)
            except (TypeError, ValueError):
                raise DQError(f"{pname} must be a number.", code="bad_param")
            if not (p["min"] <= v <= p["max"]):
                raise DQError(f"{pname} must be between {p['min']} and {p['max']}.", code="bad_param")
        out[pname] = v
    return out


def build_estimator(name: str, params: dict, seed: int):
    p = validate_params(name, params)
    if name == "logistic_regression":
        return LogisticRegression(C=p["C"], max_iter=p["max_iter"], random_state=seed)
    if name == "decision_tree":
        return DecisionTreeClassifier(random_state=seed, **p)
    if name == "random_forest":
        return RandomForestClassifier(random_state=seed, n_jobs=None, **p)
    if name == "knn":
        return KNeighborsClassifier(**p)
    if name == "svm":
        return SVC(C=p["C"], kernel=p["kernel"], gamma="scale", random_state=seed)
    if name == "linear_regression":
        return LinearRegression()
    if name == "decision_tree_regressor":
        return DecisionTreeRegressor(random_state=seed, **p)
    if name == "random_forest_regressor":
        return RandomForestRegressor(random_state=seed, n_jobs=None, **p)
    if name == "knn_regressor":
        return KNeighborsRegressor(**p)
    raise DQError(f"Unknown model '{name}'.", code="bad_model")


def build_pipeline(name: str, params: dict, seed: int, num_cols: list, cat_cols: list) -> Pipeline:
    """Preprocessing + estimator. Everything is fitted on the training data only."""
    spec = MODELS[name]
    transformers = []
    if num_cols:
        transformers.append(("num", StandardScaler() if spec["scale"] else "passthrough", list(num_cols)))
    if cat_cols:
        transformers.append(("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), list(cat_cols)))
    pre = ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)
    return Pipeline([("preprocess", pre), ("model", build_estimator(name, params, seed))])


def feature_groups(pipeline: Pipeline, num_cols: list, cat_cols: list):
    """Map each original feature to the indices of its transformed columns."""
    pre = pipeline.named_steps["preprocess"]
    groups, names = {}, []
    pos = 0
    for tname, trans, cols in pre.transformers_:
        if tname == "num":
            for c in cols:
                groups[c] = [pos]
                names.append(c)
                pos += 1
        elif tname == "cat":
            for c, cats in zip(cols, trans.categories_):
                groups[c] = list(range(pos, pos + len(cats)))
                names.extend(f"{c}={v}" for v in cats)
                pos += len(cats)
    return groups, names
