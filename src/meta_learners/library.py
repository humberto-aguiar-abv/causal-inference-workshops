"""Explicit numeric-data adapters for comparing installed causal libraries."""
import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.model_selection import StratifiedKFold


class FixedProbabilityClassifier(BaseEstimator):
    """A design probability classifier, never the fitted empirical class prior."""
    _estimator_type = "classifier"

    def __init__(self, probability=.5):
        self.probability = probability

    def fit(self, x, y):
        if not 0 < self.probability < 1 or set(np.asarray(y)) != {0, 1}:
            raise ValueError("invalid fixed probability or treatment labels")
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, x):
        p = np.full(len(x), self.probability)
        return np.column_stack((1-p, p))

    def predict(self, x):
        return (self.predict_proba(x)[:, 1] >= .5).astype(int)


class SeparateArmRegressor(BaseEstimator, RegressorMixin):
    """Fit separate regressions when EconML appends a binary treatment column."""
    def __init__(self, alpha=1.):
        self.alpha = alpha

    def fit(self, x, y):
        x, y = np.asarray(x), np.asarray(y).reshape(-1)
        a = x[:, -1]
        if set(a) != {0, 1}:
            raise ValueError("each regression fold must contain both treatment arms")
        self.model0_ = Ridge(alpha=self.alpha).fit(x[a == 0, :-1], y[a == 0])
        self.model1_ = Ridge(alpha=self.alpha).fit(x[a == 1, :-1], y[a == 1])
        return self

    def predict(self, x):
        x = np.asarray(x)
        return np.where(x[:, -1] == 1, self.model1_.predict(x[:, :-1]), self.model0_.predict(x[:, :-1]))


def fit_econml(frame, modifiers, controls=(), *, method="dr", folds=5, seed=42, known_propensity=None):
    """Fit numeric simulation inputs; modifiers and remaining controls are disjoint."""
    from econml.dml import LinearDML, CausalForestDML
    from econml.dr import DRLearner, LinearDRLearner
    xcols, wcols = list(modifiers), list(controls)
    if not xcols or set(xcols) & set(wcols) or len(set(xcols+wcols)) != len(xcols+wcols):
        raise ValueError("modifier and remaining adjustment columns must be nonempty/disjoint")
    x = frame[xcols].to_numpy(float)
    w = frame[wcols].to_numpy(float) if wcols else None
    a, y = frame.treatment.to_numpy(), frame.outcome.to_numpy(float)
    splits = list(StratifiedKFold(folds, shuffle=True, random_state=seed).split(x, a))
    classifier = FixedProbabilityClassifier(known_propensity) if known_propensity is not None else LogisticRegression(C=1., max_iter=2000, random_state=seed)
    if method in {"dr", "linear_dr"}:
        cls = DRLearner if method == "dr" else LinearDRLearner
        params = {"model_propensity": classifier, "model_regression": SeparateArmRegressor(alpha=1.),
                  "min_propensity": 1e-6, "categories": [0, 1], "cv": splits, "random_state": seed}
        if method == "dr":
            params["model_final"] = LinearRegression()
        learner = cls(**params)
    elif method in {"dml", "forest"}:
        cls = LinearDML if method == "dml" else CausalForestDML
        params = {"model_y": Ridge(alpha=1.), "model_t": classifier, "discrete_treatment": True,
                  "categories": [0, 1], "cv": splits, "random_state": seed}
        if method == "forest":
            params.update(n_estimators=100, min_samples_leaf=20, n_jobs=1)
        learner = cls(**params)
    else:
        raise ValueError("unsupported EconML learner")
    learner.fit(y, a, X=x, W=w)
    return learner
