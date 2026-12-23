"""Small S/T/X/R/DR learners and a fold-safe spend hurdle model."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

from .crossfit import _pipeline


def _data(frame, columns):
    x = frame[list(columns)].copy()
    if not len(x) or x.columns.has_duplicates:
        raise ValueError("features must be nonempty and unique")
    return x


@dataclass
class FittedLearner:
    kind: str
    columns: tuple
    models: tuple
    propensity: float = .5

    def predict(self, frame):
        x = _data(frame, self.columns)
        if self.kind == "S":
            m, = self.models
            return m.predict(x.assign(_treatment=1)) - m.predict(x.assign(_treatment=0))
        if self.kind == "T":
            m0, m1 = self.models
            return m1.predict(x) - m0.predict(x)
        if self.kind == "X":
            _, _, tau0, tau1 = self.models
            return self.propensity*tau0.predict(x) + (1-self.propensity)*tau1.predict(x)
        if self.kind == "R":
            transform, model = self.models
            z = transform.transform(x)
            if hasattr(z, "toarray"):
                z = z.toarray()
            return model.predict(np.column_stack((np.ones(len(x)), z)))
        if self.kind == "DR":
            return self.models[0].predict(x)
        raise ValueError("unknown learner")


def fit_baseline(kind, frame, columns, *, propensity=.5, nonlinear=False, seed=42):
    x = _data(frame, columns)
    a, y = frame.treatment.to_numpy(), frame.outcome.to_numpy(dtype=float)
    if set(a) != {0, 1} or not np.isfinite(y).all():
        raise ValueError("both treatment arms and finite outcome are required")
    if not 0 < propensity < 1:
        raise ValueError("mixing propensity must lie strictly between zero and one")
    base, _ = _pipeline(x, False, nonlinear, seed=seed)
    if kind == "S":
        xs = x.assign(_treatment=a)
        model, _ = _pipeline(xs, False, nonlinear, seed=seed)
        return FittedLearner(kind, tuple(columns), (model.fit(xs, y),), propensity)
    if kind not in {"T", "X"}:
        raise ValueError("kind must be S, T or X")
    m0 = clone(base).fit(x.loc[a == 0], y[a == 0])
    m1 = clone(base).fit(x.loc[a == 1], y[a == 1])
    if kind == "T":
        return FittedLearner(kind, tuple(columns), (m0, m1), propensity)
    # Control pseudo-effects are m1-Y; treated pseudo-effects are Y-m0.
    tau0 = clone(base).fit(x.loc[a == 0], m1.predict(x.loc[a == 0])-y[a == 0])
    tau1 = clone(base).fit(x.loc[a == 1], y[a == 1]-m0.predict(x.loc[a == 1]))
    return FittedLearner(kind, tuple(columns), (m0, m1, tau0, tau1), propensity)


def _aligned(frame, nuisance):
    if not np.array_equal(frame.row_id.to_numpy(), nuisance.row_id):
        raise ValueError("nuisance predictions and rows must be identically aligned")


def fit_r(frame, modifiers, nuisance):
    _aligned(frame, nuisance)
    x = _data(frame, modifiers)
    pipe, _ = _pipeline(x, False, False, seed=42)
    transform = pipe.named_steps["preprocess"].fit(x)
    z = transform.transform(x)
    if hasattr(z, "toarray"):
        z = z.toarray()
    design = np.column_stack((np.ones(len(x)), z))
    residual_a = frame.treatment.to_numpy()-nuisance.propensity
    residual_y = frame.outcome.to_numpy()-nuisance.outcome_mean
    if np.mean(residual_a**2) <= 1e-12:
        raise ValueError("insufficient residual treatment variation")
    model = LinearRegression(fit_intercept=False).fit(residual_a[:, None]*design, residual_y)
    return FittedLearner("R", tuple(modifiers), (transform, model))


def fit_dr(frame, modifiers, nuisance, *, nonlinear=False):
    from .scores import dr_scores
    _aligned(frame, nuisance)
    x = _data(frame, modifiers)
    score = dr_scores(frame.outcome, frame.treatment, nuisance.propensity, nuisance.mu0, nuisance.mu1)
    model, _ = _pipeline(x, False, nonlinear, seed=42)
    model.fit(x, score.scores)
    return FittedLearner("DR", tuple(modifiers), (model,))


class HurdleRegressor(BaseEstimator, RegressorMixin):
    """Fold-local P(spend>0) times E[spend | spend>0]."""
    def __init__(self, classifier=None, regressor=None, min_positive=10):
        self.classifier = classifier
        self.regressor = regressor
        self.min_positive = min_positive

    def fit(self, x, y):
        y = np.asarray(y, float)
        if not np.isfinite(y).all() or (y < 0).any():
            raise ValueError("hurdle outcome must be finite and nonnegative")
        positive = y > 0
        if positive.sum() < self.min_positive or (~positive).sum() == 0:
            raise ValueError("insufficient positive or zero outcomes for hurdle model")
        classifier = self.classifier if self.classifier is not None else LogisticRegression(max_iter=2000)
        regressor = self.regressor if self.regressor is not None else Ridge(alpha=1.)
        self.classifier_ = clone(classifier).fit(x, positive.astype(int))
        self.regressor_ = clone(regressor).fit(x[positive], y[positive])
        return self

    def predict(self, x):
        return self.classifier_.predict_proba(x)[:, 1] * self.regressor_.predict(x)


def crossfit_hurdle(frame, columns, *, folds=5, seed=42, min_positive=10):
    """Fit preprocessing and both hurdle components inside each arm/fold.

    An unsupported fold is reported explicitly with unavailable predictions;
    nonspenders remain in the causal sample.
    """
    x = _data(frame, columns)
    a, y = frame.treatment.to_numpy(), frame.outcome.to_numpy(dtype=float)
    if set(a) != {0, 1} or not np.isfinite(y).all() or (y < 0).any():
        raise ValueError("hurdle comparison requires both arms and finite nonnegative outcomes")
    predictions = np.full((len(frame), 2), np.nan)
    diagnostics = []
    split = StratifiedKFold(folds, shuffle=True, random_state=seed)
    for fold, (train, held) in enumerate(split.split(x, a)):
        for arm in (0, 1):
            arm_train = train[a[train] == arm]
            pipe, _ = _pipeline(x, False, False, seed=seed)
            model = Pipeline([('preprocess', pipe.named_steps['preprocess']),
                              ('hurdle', HurdleRegressor(min_positive=min_positive))])
            try:
                model.fit(x.iloc[arm_train], y[arm_train])
                predictions[held, arm] = model.predict(x.iloc[held])
                status = 'ok'
            except ValueError as exc:
                if 'insufficient positive or zero outcomes' not in str(exc):
                    raise
                status = str(exc)
            diagnostics.append({'fold': fold, 'arm': arm, 'n_train': len(arm_train),
                                'positive': int(np.sum(y[arm_train] > 0)), 'status': status})
    return predictions, pd.DataFrame(diagnostics)
