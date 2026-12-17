"""Model registry: the machine learning algorithms and their tunable hyperparameters."""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from .errors import DQError

# Five classification models evaluated in the research paper
PAPER_MODELS = (
    "logistic_regression",
    "decision_tree",
    "random_forest",
    "svm",
    "xgboost",
)


class XGBLabelWrapper(BaseEstimator, ClassifierMixin):
    """Thin scikit-learn compatible wrapper around xgboost.XGBClassifier.

    Encodes string target labels to 0..K-1 on fit and decodes predictions back
    to original string labels so XGBoost behaves identically to sklearn classifiers
    in both FastAPI server and Pyodide browser runtimes.
    """

    def __init__(self, n_estimators=100, max_depth=4, learning_rate=0.1, random_state=42):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.random_state = random_state

    def fit(self, X, y):
        try:
            from xgboost import XGBClassifier
        except Exception as exc:
            raise DQError(
                f"XGBoost is not installed in this Python runtime ({exc}). Install xgboost>=2.0.",
                code="missing_dependency",
            )
        y_str = np.asarray(y).astype(str)
        self._le = LabelEncoder()
        y_enc = self._le.fit_transform(y_str)
        self.classes_ = self._le.classes_
        n_classes = len(self.classes_)
        objective = "binary:logistic" if n_classes == 2 else "multi:softprob"
        kwargs = {
            "n_estimators": int(self.n_estimators),
            "max_depth": int(self.max_depth),
            "learning_rate": float(self.learning_rate),
            "random_state": int(self.random_state),
            "objective": objective,
            "eval_metric": "logloss" if n_classes == 2 else "mlogloss",
            "n_jobs": 1,
            "tree_method": "hist",
            "verbosity": 0,
        }
        if n_classes > 2:
            kwargs["num_class"] = n_classes
        self._clf = XGBClassifier(**kwargs)
        self._clf.fit(np.asarray(X, dtype=float), y_enc)
        return self

    def predict(self, X):
        pred_enc = self._clf.predict(np.asarray(X, dtype=float))
        return self._le.inverse_transform(np.asarray(pred_enc, dtype=int))

    def predict_proba(self, X):
        return self._clf.predict_proba(np.asarray(X, dtype=float))


MODELS = {
    # ---------------- classification (five paper models first)
    "logistic_regression": {
        "label": "Logistic Regression", "task": "classification", "scale": True, "family": "linear", "paper": True,
        "params": {
            "C": {"type": "float", "default": 1.0, "min": 0.0001, "max": 1000, "help": "Inverse regularisation strength"},
            "max_iter": {"type": "int", "default": 1000, "min": 100, "max": 10000},
        },
    },
    "decision_tree": {
        "label": "Decision Tree", "task": "classification", "scale": False, "family": "tree", "paper": True,
        "params": {
            "max_depth": {"type": "int_or_none", "default": None, "min": 1, "max": 50},
            "min_samples_leaf": {"type": "int", "default": 1, "min": 1, "max": 100},
            "criterion": {"type": "choice", "default": "gini", "choices": ["gini", "entropy"]},
        },
    },
    "random_forest": {
        "label": "Random Forest", "task": "classification", "scale": False, "family": "tree", "paper": True,
        "params": {
            "n_estimators": {"type": "int", "default": 100, "min": 10, "max": 300},
            "max_depth": {"type": "int_or_none", "default": None, "min": 1, "max": 50},
            "min_samples_leaf": {"type": "int", "default": 1, "min": 1, "max": 100},
        },
    },
    "svm": {
        "label": "Support Vector Machine", "task": "classification", "scale": True, "family": "kernel", "paper": True,
        "params": {
            "C": {"type": "float", "default": 1.0, "min": 0.001, "max": 1000},
            "kernel": {"type": "choice", "default": "rbf", "choices": ["rbf", "linear"]},
        },
    },
    "xgboost": {
        "label": "XGBoost", "task": "classification", "scale": False, "family": "kernel", "paper": True,
        "params": {
            "n_estimators": {"type": "int", "default": 100, "min": 10, "max": 300},
            "max_depth": {"type": "int", "default": 4, "min": 1, "max": 16},
            "learning_rate": {"type": "float", "default": 0.1, "min": 0.01, "max": 1.0},
        },
    },
    "knn": {
        "label": "K-Nearest Neighbors", "task": "classification", "scale": True, "family": "kernel", "paper": False,
        "params": {
            "n_neighbors": {"type": "int", "default": 5, "min": 1, "max": 50},
            "weights": {"type": "choice", "default": "uniform", "choices": ["uniform", "distance"]},
        },
    },
    # ---------------- regression
    "linear_regression": {
        "label": "Linear Regression", "task": "regression", "scale": True, "family": "linear", "paper": False, "params": {},
    },
    "decision_tree_regressor": {
        "label": "Decision Tree Regressor", "task": "regression", "scale": False, "family": "tree", "paper": False,
        "params": {
            "max_depth": {"type": "int_or_none", "default": None, "min": 1, "max": 50},
            "min_samples_leaf": {"type": "int", "default": 1, "min": 1, "max": 100},
        },
    },
    "random_forest_regressor": {
        "label": "Random Forest Regressor", "task": "regression", "scale": False, "family": "tree", "paper": False,
        "params": {
            "n_estimators": {"type": "int", "default": 100, "min": 10, "max": 300},
            "max_depth": {"type": "int_or_none", "default": None, "min": 1, "max": 50},
            "min_samples_leaf": {"type": "int", "default": 1, "min": 1, "max": 100},
        },
    },
    "knn_regressor": {
        "label": "K-Nearest Neighbors Regressor", "task": "regression", "scale": True, "family": "kernel", "paper": False,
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
    if name == "xgboost":
        return XGBLabelWrapper(random_state=seed, **p)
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
