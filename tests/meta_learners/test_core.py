"""Deterministic contracts for nuisance isolation, targets and policy arithmetic."""
import numpy as np
import pandas as pd
import pytest

from src.meta_learners.crossfit import crossfit_nuisances
from src.meta_learners.data import audit_raw, split_rows, validate_features
from src.meta_learners.evaluation import pehe, validation_losses
from src.meta_learners.learners import fit_dr, fit_r
from src.meta_learners.library import FixedProbabilityClassifier
from src.meta_learners.policy import freeze_top_fraction, paired_value, policy_scores, prioritization_contrast, outcome_value_scores
from src.meta_learners.scores import dr_scores, plr_score
from src.propensity_score.aipw import aipw_from_predictions
from src.meta_learners.simulation import simulate_campaign


def test_exact_dr_and_plr_scores():
    x = np.repeat([0., 1.], 20)
    a = np.tile([0., 1.], 20)
    m0, m1 = 10+x, 12+x
    y = np.where(a, m1, m0)
    np.testing.assert_allclose(dr_scores(y, a, np.full(40, .5), m0, m1).scores, 2, atol=1e-10, rtol=0)
    np.testing.assert_allclose(dr_scores(m0, a, np.full(40, .5), m0, m0).scores, 0, atol=1e-10, rtol=0)
    np.testing.assert_allclose(plr_score(y, a, np.full(40, .5), (m0+m1)/2).estimate, 2, atol=1e-10, rtol=0)


def test_restricted_modifier_r_target_differs_from_unweighted_cate():
    propensity = np.array([.1, .5])
    tau = np.array([0., 4.])
    weights = propensity*(1-propensity)
    assert tau.mean() == 2
    assert np.isclose(np.sum(weights*tau)/np.sum(weights), 1/.34)


def test_crossfit_row_isolation_and_reproducibility():
    frame, _ = simulate_campaign(250, seed=4, assignment="randomized")
    args = dict(folds=5, seed=42, known_propensity=.5, tune=False)
    nuisance = crossfit_nuisances(frame, ["L", "R", "B"], **args)
    assert set(nuisance.fold) == set(range(5))
    for row_id, fold in zip(nuisance.row_id, nuisance.fold):
        assert row_id not in nuisance.training_ids[fold]
    again = crossfit_nuisances(frame, ["L", "R", "B"], **args)
    np.testing.assert_array_equal(nuisance.fold, again.fold)
    np.testing.assert_allclose(nuisance.mu0, again.mu0)
    assert np.isfinite(fit_r(frame, ["R", "B"], nuisance).predict(frame)).all()
    dr = fit_dr(frame, ["R", "B"], nuisance)
    predictions = dr.predict(frame)
    assert np.isfinite(predictions).all()
    scores = dr_scores(frame.outcome, frame.treatment, nuisance.propensity, nuisance.mu0, nuisance.mu1)
    # Ridge in this pipeline leaves its intercept unpenalized, giving the same-row mean identity.
    assert np.isclose(predictions.mean(), scores.estimate, atol=1e-10)


def test_invalid_features_alignment_and_support():
    with pytest.raises(ValueError):
        validate_features(["history", "spend"])
    frame, _ = simulate_campaign(100, seed=3)
    with pytest.raises(ValueError):
        crossfit_nuisances(frame, ["L", "outcome"], tune=False)
    with pytest.raises(ValueError):
        dr_scores([1, 2], [0, 1], [0.5, 1.1], [0, 0], [1, 1])
    with pytest.raises(ValueError):
        plr_score([1, 2], [0, 1], [0, 1], [0, 0])
    nuisance = crossfit_nuisances(frame, ['L', 'R', 'B'], folds=2, known_propensity=.5, tune=False)
    with pytest.raises(ValueError, match='row IDs'):
        validation_losses(frame.outcome, frame.treatment, nuisance, np.ones(len(frame)), 1., row_ids=frame.row_id.iloc[::-1])


def test_dr_double_robust_oracle_fixtures():
    a = np.tile([0, 1], 20)
    truth0, truth1 = np.full(40, 10.), np.full(40, 12.)
    y = np.where(a, truth1, truth0)
    score = dr_scores(y, a, np.full(40, .5), np.full(40, 8.), np.full(40, 9.))
    assert np.isclose(score.estimate, 2.)
    for p in (.1, .4, .8):
        score = dr_scores(y, a, np.full(40, p), truth0, truth1)
        np.testing.assert_allclose(score.scores, 2.)


def test_dr_arithmetic_matches_existing_aipw_without_modifying_it():
    y = np.array([1., 4., 2., 7.])
    a = np.array([0, 1, 0, 1])
    p = np.array([.2, .6, .4, .8])
    m0, m1 = np.full(4, 2.), np.full(4, 5.)
    new = dr_scores(y, a, p, m0, m1, clip=1e-6)
    old = aipw_from_predictions(y, a, p, m1, m0, eps=1e-6)
    np.testing.assert_allclose(new.scores, old.scores, rtol=0, atol=1e-12)


def test_policy_ties_pairing_cost_and_undefined_group():
    scores = [1., 4., 4., 2., 3.]
    ids = list("abcde")
    policy = freeze_top_fraction(scores, ids, model_id="v1", capacity=.4)
    chosen = policy.apply(scores, ids, model_id="v1")
    np.testing.assert_array_equal(chosen, [0, 1, 1, 0, 0])
    with pytest.raises(ValueError):
        policy.apply(scores, ids, model_id="v2")
    phi = np.array([1., 2., 3., 4., 5.])
    np.testing.assert_allclose(policy_scores(chosen, phi), chosen*(.4*phi-.05))
    out = paired_value(chosen, np.zeros(5), phi)
    assert np.isclose(out["estimate"], np.mean(chosen*(.4*phi-.05)))
    assert np.isnan(prioritization_contrast(np.zeros(5), phi)["estimate"])


def test_policy_outcome_value_identity_against_dr_effect():
    a = np.array([0, 1, 1, 0])
    y = np.array([1., 5., 2., 3.])
    e = np.array([.2, .6, .4, .8])
    m0, m1 = np.full(4, 2.), np.full(4, 4.)
    pi = np.array([1, 0, 1, 0])
    score = dr_scores(y, a, e, m0, m1).scores
    difference = outcome_value_scores(pi, a, y, e, m0, m1)-outcome_value_scores(np.zeros(4), a, y, e, m0, m1)
    np.testing.assert_allclose(difference, pi*score, atol=1e-12)


def test_simulation_and_fixed_propensity():
    obs, truth = simulate_campaign(100, seed=42)
    same, same_truth = simulate_campaign(100, seed=42)
    pd.testing.assert_frame_equal(obs, same)
    np.testing.assert_array_equal(truth.cate, same_truth.cate)
    assert not {"cate", "mu0", "mu1", "y0", "y1"} & set(obs)
    assert truth.population_ate == 2
    fixed = FixedProbabilityClassifier(.3).fit(np.ones((4, 1)), [0, 1, 1, 1])
    np.testing.assert_allclose(fixed.predict_proba(np.ones((3, 1)))[:, 1], .3)
    assert pehe(truth.cate, truth.cate)["pehe"] == 0


def test_split_manifest_does_not_drop_rows():
    obs, _ = simulate_campaign(200, seed=7, assignment="randomized")
    parts, ids = split_rows(obs)
    assert sorted(map(len, parts.values())) == [40, 40, 120]
    assert len(set().union(*map(set, ids.values()))) == len(obs)
    assert all(part.treatment.nunique() == 2 for part in parts.values())
