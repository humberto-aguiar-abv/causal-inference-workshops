"""Auditable, fold-local nuisance fitting for binary-treatment scores."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


@dataclass
class NuisancePredictions:
    row_id: np.ndarray
    propensity: np.ndarray
    mu0: np.ndarray
    mu1: np.ndarray
    outcome_mean: np.ndarray
    fold: np.ndarray
    training_ids: tuple
    fitted_models: tuple
    configuration: dict


def _pipeline(frame, classifier, nonlinear, *, seed):
    numeric = list(frame.select_dtypes(include=[np.number, "bool"]).columns)
    categorical = [x for x in frame.columns if x not in numeric]
    preprocessing = ColumnTransformer([
        ("numeric", Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)), ("scale", StandardScaler())]), numeric),
        ("categorical", Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="__missing__")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical),
    ])
    if nonlinear:
        estimator = (RandomForestClassifier if classifier else RandomForestRegressor)(n_estimators=100, max_depth=6, min_samples_leaf=50, random_state=seed, n_jobs=1)
        params = {"model__min_samples_leaf": [50, 100]}
    elif classifier:
        estimator, params = LogisticRegression(max_iter=2000, random_state=seed), {"model__C": [.1, 1.]}
    else:
        estimator, params = Ridge(), {"model__alpha": [.1, 10.]}
    return Pipeline([("preprocess", preprocessing), ("model", estimator)]), params


def _fit_model(x, y, *, classifier, nonlinear, seed, tune):
    pipe, params = _pipeline(x, classifier, nonlinear, seed=seed)
    if tune:
        cv = (StratifiedKFold(3, shuffle=True, random_state=seed) if classifier
              else KFold(3, shuffle=True, random_state=seed))
        pipe = GridSearchCV(pipe, params, cv=cv, n_jobs=1, error_score="raise")
    return pipe.fit(x, y)


def _validate(frame, columns):
    if len(columns) == 0 or len(columns) != len(set(columns)):
        raise ValueError("adjustment columns must be nonempty and unique")
    forbidden = {"row_id", "treatment", "outcome", "spend", "conversion", "visit", "segment", "cate", "mu0", "mu1", "propensity", "y0", "y1"}
    if set(columns) & forbidden:
        raise ValueError("post-treatment or oracle column in adjustment set")
    if frame.row_id.duplicated().any() or frame.row_id.isna().any():
        raise ValueError("row IDs must be unique and present")
    a, y = frame.treatment.to_numpy(), frame.outcome.to_numpy(dtype=float)
    if set(a) != {0, 1} or not np.isfinite(y).all():
        raise ValueError("both treatment arms and finite outcomes are required")


def crossfit_nuisances(frame, adjustment_columns, *, folds=5, seed=42, known_propensity=None, nonlinear=False, tune=True):
    """Each training observation gets predictions from models not fitted on it."""
    columns = list(adjustment_columns)
    _validate(frame, columns)
    if known_propensity is not None and not 0 < known_propensity < 1:
        raise ValueError("known propensity must be strictly between zero and one")
    x, a, y = frame[columns], frame.treatment.to_numpy(), frame.outcome.to_numpy(dtype=float)
    ids = frame.row_id.to_numpy()
    n = len(frame)
    predictions = np.full((n, 4), np.nan)
    fold_ids = np.full(n, -1)
    trainings, models = [], []
    split = StratifiedKFold(folds, shuffle=True, random_state=seed)
    for k, (tr, held) in enumerate(split.split(x, a)):
        if any(np.sum(a[tr] == arm) < (3 if tune else 1) for arm in (0, 1)):
            raise ValueError("fold training data lacks sufficient arm observations")
        arm_models = [_fit_model(x.iloc[tr[a[tr] == arm]], y[tr[a[tr] == arm]], classifier=False, nonlinear=nonlinear, seed=seed+k, tune=tune) for arm in (0, 1)]
        mean_model = _fit_model(x.iloc[tr], y[tr], classifier=False, nonlinear=nonlinear, seed=seed+k, tune=tune)
        p_model = None if known_propensity is not None else _fit_model(x.iloc[tr], a[tr], classifier=True, nonlinear=nonlinear, seed=seed+k, tune=tune)
        p = np.full(len(held), known_propensity) if p_model is None else p_model.predict_proba(x.iloc[held])[:, list(p_model.classes_).index(1)]
        predictions[held] = np.column_stack((p, arm_models[0].predict(x.iloc[held]), arm_models[1].predict(x.iloc[held]), mean_model.predict(x.iloc[held])))
        fold_ids[held] = k
        trainings.append(tuple(ids[tr]))
        models.append((p_model, arm_models[0], arm_models[1], mean_model))
    if (fold_ids < 0).any() or not np.isfinite(predictions).all():
        raise ValueError("incomplete or nonfinite out-of-fold predictions")
    return NuisancePredictions(ids.copy(), *[predictions[:, i] for i in range(4)], fold_ids,
                               tuple(trainings), tuple(models), {"folds": folds, "seed": seed, "known_propensity": known_propensity, "nonlinear": nonlinear, "tune": tune, "adjustment_columns": columns})


def fit_evaluation_nuisances(frame, adjustment_columns, *, seed=42, known_propensity=None, nonlinear=False, tune=True):
    """Fit nuisances on training only, for later validation and audit scoring."""
    _validate(frame, adjustment_columns)
    if known_propensity is not None and not 0 < known_propensity < 1:
        raise ValueError("known propensity must be strictly between zero and one")
    x, a, y = frame[list(adjustment_columns)], frame.treatment.to_numpy(), frame.outcome.to_numpy(dtype=float)
    p = None if known_propensity is not None else _fit_model(x, a, classifier=True, nonlinear=nonlinear, seed=seed, tune=tune)
    m0 = _fit_model(x.loc[a == 0], y[a == 0], classifier=False, nonlinear=nonlinear, seed=seed, tune=tune)
    m1 = _fit_model(x.loc[a == 1], y[a == 1], classifier=False, nonlinear=nonlinear, seed=seed, tune=tune)
    ell = _fit_model(x, y, classifier=False, nonlinear=nonlinear, seed=seed, tune=tune)
    return {"models": (p, m0, m1, ell), "columns": list(adjustment_columns), "known_propensity": known_propensity, "training_ids": tuple(frame.row_id)}


def predict_nuisances(fit, frame):
    x = frame[fit["columns"]]
    p, m0, m1, ell = fit["models"]
    e = np.full(len(x), fit["known_propensity"]) if p is None else p.predict_proba(x)[:, list(p.classes_).index(1)]
    return NuisancePredictions(frame.row_id.to_numpy().copy(), e, m0.predict(x), m1.predict(x), ell.predict(x), np.full(len(x), -1), (fit["training_ids"],), (fit["models"],), {"source": "training-only evaluation nuisances"})


def fit_binary_outcome_nuisances(frame, adjustment_columns, *, outcome_column='conversion', seed=42):
    """Train arm-specific binary conditional means, with unstratified inner folds."""
    _validate(frame, adjustment_columns)
    x = frame[list(adjustment_columns)]
    a, y = frame.treatment.to_numpy(), frame[outcome_column].to_numpy()
    if not np.isin(y, [0, 1]).all():
        raise ValueError("binary outcome must be observed and coded 0/1")
    models = []
    for arm in (0, 1):
        arm_x, arm_y = x.loc[a == arm], y[a == arm]
        if set(arm_y) != {0, 1}:
            raise ValueError(f"arm {arm} lacks positive or negative outcome events")
        pipe, _ = _pipeline(arm_x, True, False, seed=seed)
        calibrated = CalibratedClassifierCV(estimator=pipe, method='sigmoid',
                                            cv=KFold(3, shuffle=True, random_state=seed+1))
        search = GridSearchCV(calibrated, {'estimator__model__C': [.1, 1.]},
                              scoring='neg_log_loss', cv=KFold(3, shuffle=True, random_state=seed),
                              n_jobs=1, error_score='raise')
        models.append(search.fit(arm_x, arm_y))
    return {'models': tuple(models), 'columns': list(adjustment_columns),
            'outcome_column': outcome_column, 'training_ids': tuple(frame.row_id)}


def predict_binary_outcomes(fit, frame):
    x = frame[fit['columns']]
    predictions = [model.predict_proba(x)[:, list(model.classes_).index(1)] for model in fit['models']]
    if any(np.any((p < 0) | (p > 1)) or not np.isfinite(p).all() for p in predictions):
        raise ValueError("binary-outcome nuisance predictions must be probabilities")
    return tuple(predictions)
