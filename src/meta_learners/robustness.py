"""Declared robustness configurations and DoubleML IRM sensitivity adapter."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge

from .scores import dr_scores
from .simulation import simulate_campaign


def repeated_fold_configurations():
    """Hold outer data fixed and report all declared internal-fold settings."""
    return [{"seed": seed, "folds": folds} for seed in (42, 43, 44) for folds in (2, 5)]


def oracle_dr_regimes(*, repetitions=40, n=2000, seed=101):
    """Repeated simulated oracle/misspecified score regimes, not fitted learners."""
    rows = []
    for rep in range(repetitions):
        frame, truth = simulate_campaign(n, seed=seed+rep, assignment='observational')
        for name, correct_e, correct_m in [
            ('both oracle', True, True), ('only propensity oracle', True, False),
            ('only outcomes oracle', False, True), ('both misspecified', False, False),
        ]:
            e = truth.propensity if correct_e else np.full(n, .5)
            m0 = truth.mu0 if correct_m else np.full(n, 20.)
            m1 = truth.mu1 if correct_m else np.full(n, 22.)
            result = dr_scores(frame.outcome, frame.treatment, e, m0, m1)
            rows.append({'replicate': rep, 'regime': name, 'estimate': result.estimate,
                         'se': result.standard_error, 'truth': truth.population_ate,
                         'covered': abs(result.estimate-truth.population_ate) <= 1.96*result.standard_error})
    records = pd.DataFrame(rows)
    records['squared_error'] = (records.estimate-records.truth)**2
    summary = records.groupby('regime').agg(mean=('estimate', 'mean'), empirical_sd=('estimate', 'std'),
                                           mean_se=('se', 'mean'), coverage=('covered', 'mean'),
                                           mse=('squared_error', 'mean'))
    summary['rmse'] = np.sqrt(summary.pop('mse'))
    summary['bias'] = summary['mean']-2.
    summary['bias_mc_se'] = summary['empirical_sd']/np.sqrt(repetitions)
    summary['coverage_mc_se'] = np.sqrt(summary.coverage*(1-summary.coverage)/repetitions)
    return records, summary


def propensity_efficiency_experiment(*, repetitions=40, n=2000, seed=301):
    """Compare known versus fitted probabilities in repeated randomized samples."""
    from .crossfit import crossfit_nuisances
    rows = []
    for rep in range(repetitions):
        frame, truth = simulate_campaign(n, seed=seed+rep, assignment='randomized')
        nuisance = crossfit_nuisances(frame, ['L', 'R', 'B'], folds=5, seed=42, tune=False)
        for name, propensity in [('known', np.full(n, .5)), ('estimated', nuisance.propensity)]:
            score = dr_scores(frame.outcome, frame.treatment, propensity, nuisance.mu0, nuisance.mu1)
            rows.append({'replicate': rep, 'propensity': name, 'estimate': score.estimate,
                         'error': score.estimate-truth.population_ate})
    records = pd.DataFrame(rows)
    summary = records.groupby('propensity').agg(bias=('error', 'mean'), empirical_sd=('estimate', 'std'))
    summary['bias_mc_se'] = summary.empirical_sd/np.sqrt(repetitions)
    return records, summary


def randomized_sharp_null_permutations(*, repetitions=19, n=600, seed=202):
    """Repeat development selection and audit under a simulated sharp null.

    Assignment is shuffled within the fixed outer blocks, preserving their arm
    counts. The same outcome is used under both assignments in this isolated
    experiment; this is not a generic permutation test for observational data.
    """
    from .crossfit import crossfit_nuisances, fit_evaluation_nuisances, predict_nuisances
    from .data import split_rows
    from .evaluation import validation_losses
    from .learners import fit_baseline, fit_dr
    from .policy import freeze_top_fraction, paired_value
    from .scores import plr_score

    frame, truth = simulate_campaign(n, seed=seed, assignment='randomized', effect='null')
    frame['outcome'] = truth.y0
    fixed_parts, _ = split_rows(frame, seed=seed)
    rng = np.random.default_rng(seed)
    rows = []
    cols = ['L', 'R', 'B']
    for rep in range(repetitions + 1):
        parts = {name: part.copy() for name, part in fixed_parts.items()}
        if rep:
            for part in parts.values():
                part['treatment'] = rng.permutation(part.treatment.to_numpy())
        train, validation, test = parts['train'], parts['validation'], parts['test']
        oof = crossfit_nuisances(train, cols, folds=5, seed=seed, known_propensity=.5, tune=False)
        nuisance_fit = fit_evaluation_nuisances(train, cols, seed=seed, known_propensity=.5, tune=False)
        val_nuisance = predict_nuisances(nuisance_fit, validation)
        audit_nuisance = predict_nuisances(nuisance_fit, test)
        candidates = {'T': fit_baseline('T', train, cols), 'DR': fit_dr(train, cols, oof)}
        constant = plr_score(train.outcome, train.treatment, oof.propensity, oof.outcome_mean).estimate
        losses = {name: validation_losses(validation.outcome, validation.treatment, val_nuisance, model.predict(validation), constant, row_ids=validation.row_id)['dr_proxy_mse'] for name, model in candidates.items()}
        selected = min(candidates, key=lambda name: (losses[name], name))
        model = candidates[selected]
        val_score = model.predict(validation)
        if np.ptp(val_score) <= 1e-12:
            raise ValueError('simulation produced constant policy scores')
        policy = freeze_top_fraction(val_score, validation.row_id, model_id=selected)
        action = policy.apply(model.predict(test), test.row_id, model_id=selected)
        score = dr_scores(test.outcome, test.treatment, audit_nuisance.propensity, audit_nuisance.mu0, audit_nuisance.mu1)
        value = paired_value(action, np.zeros(len(test)), score.scores, margin=1., contact_cost=0.)
        rows.append({'replicate': rep, 'kind': 'observed' if rep == 0 else 'permutation',
                     'selected': selected, 'ate': score.estimate, 'policy_incremental_outcome': value['estimate']})
    return pd.DataFrame(rows)


def fit_doubleml(frame, columns, *, model="IRM", folds=5, seed=42):
    """Cross-fitted aggregate PLR or IRM with fixed, explicit nuisance models."""
    import doubleml as dml
    from sklearn.model_selection import StratifiedKFold
    if model not in {"IRM", "PLR"}:
        raise ValueError("model must be IRM or PLR")
    xcols = list(columns)
    data = frame[xcols + ["outcome", "treatment"]].copy()
    if not np.isfinite(data.to_numpy(dtype=float)).all() or set(data.treatment) != {0, 1}:
        raise ValueError("DoubleML data must be finite with two treatment arms")
    obj = dml.DoubleMLData(data, "outcome", "treatment", x_cols=xcols)
    outcome = Ridge(alpha=1.)
    treatment = LogisticRegression(C=1., max_iter=2000, random_state=seed)
    if model == "IRM":
        fit = dml.DoubleMLIRM(obj, ml_g=outcome, ml_m=treatment, n_folds=folds, score="ATE",
                              normalize_ipw=False, trimming_rule="truncate", trimming_threshold=1e-6,
                              draw_sample_splitting=False)
    else:
        fit = dml.DoubleMLPLR(obj, ml_l=outcome, ml_m=treatment, n_folds=folds,
                              score="partialling out", draw_sample_splitting=False)
    splits = list(StratifiedKFold(folds, shuffle=True, random_state=seed).split(data[xcols], data.treatment))
    fit.set_sample_splitting(splits)
    fit.fit(n_jobs_cv=1, store_predictions=True)
    return fit


def irm_sensitivity(fit, *, strengths=(0., .01, .05, .1), rho=1., null_hypothesis=0.):
    """Use the installed DoubleML IRM method; never replace failures with numbers."""
    if fit.__class__.__name__ != "DoubleMLIRM":
        raise ValueError("IRM sensitivity requires a fitted DoubleMLIRM")
    rows = []
    for strength in strengths:
        if not 0 <= strength < 1 or not -1 <= rho <= 1:
            raise ValueError("sensitivity parameters outside documented domain")
        fit.sensitivity_analysis(cf_y=strength, cf_d=strength, rho=rho, null_hypothesis=null_hypothesis)
        params = fit.sensitivity_params
        rows.append({"cf_y": strength, "cf_d": strength, "rho": rho, "null_hypothesis": null_hypothesis,
                     "theta_lower": float(np.asarray(params["theta"]["lower"]).flat[0]),
                     "theta_upper": float(np.asarray(params["theta"]["upper"]).flat[0]),
                     "ci_lower": float(np.asarray(params["ci"]["lower"]).flat[0]),
                     "ci_upper": float(np.asarray(params["ci"]["upper"]).flat[0]),
                     "robustness_value": float(np.asarray(params["rv"]).flat[0])})
    return pd.DataFrame(rows)


def slow_simulation_check(*, repetitions=500, n=2000, seed=501):
    """Repeated score metrics and held-out simulated policy regret."""
    from .learners import fit_baseline
    records, summary = oracle_dr_regimes(repetitions=repetitions, n=n, seed=seed)
    regret = []
    for rep in range(repetitions):
        train, _ = simulate_campaign(n, seed=seed+2*rep, assignment='randomized')
        evaluation, truth = simulate_campaign(n, seed=seed+2*rep+1, assignment='randomized')
        learner = fit_baseline('T', train, ['L', 'R', 'B'], propensity=.5)
        net_truth = .4*truth.cate-.05
        action = .4*learner.predict(evaluation)-.05 > 0
        regret.append(float(np.mean(np.maximum(net_truth, 0)-action*net_truth)))
    regret = np.asarray(regret)
    return summary, {'repetitions': repetitions, 'observations_per_sample': n,
                     'policy_regret_mean': float(regret.mean()),
                     'policy_regret_mc_se': float(regret.std(ddof=1)/np.sqrt(repetitions))}


def _main():
    import argparse
    import json
    import time
    from pathlib import Path
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--slow', action='store_true', required=True)
    parser.add_argument('--repetitions', type=int, default=500)
    parser.add_argument('--output', default='work/meta_learners/slow-simulation.json')
    args = parser.parse_args()
    start = time.monotonic()
    summary, regret = slow_simulation_check(repetitions=args.repetitions)
    payload = {'score_summary': summary.reset_index().to_dict(orient='records'),
               'policy_regret': regret, 'elapsed_seconds': time.monotonic()-start,
               'caveat': 'Simulation only; score SEs treat nuisance predictions as fixed.'}
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2))
    print(json.dumps(payload, indent=2))


if __name__ == '__main__':
    _main()
