import numpy as np
import pandas as pd

from src.synthetic_control.diagnostics import fit_metrics, effective_donors, placebo_rank, placebo_comparisons, placebo_analysis, sensitivity_refits
from src.synthetic_control.estimator import fit_synthetic_control
from src.synthetic_control.examples import artificial_panel


def test_metrics_concentration_and_sign():
    g = pd.Series([1., 3., 5.], index=[2000,2001,2002])
    a, b = fit_metrics(g), fit_metrics(-g)
    assert a['residual_mean'] == 3 and np.isclose(a['residual_slope'],2)
    assert a['mspe'] == b['mspe'] and np.isclose(a['residual_slope'], -b['residual_slope'])
    assert effective_donors([.25]*4) == 4 and effective_donors([1,0]) == 1


def test_rank_ties_exclusions_and_empty():
    result = placebo_rank(2, [1,2,3])
    assert result['fraction'] == .75 and result['resolution'] == .25 and result['count_ge'] == 2
    assert np.isnan(placebo_rank(2, [])['fraction'])
    placebos = pd.DataFrame({'status':['success','success','failed'], 'ratio_available':[True,False,False],
                              'ratio':[2,np.nan,np.nan], 'pre_mspe':[2,0,np.nan]}, index=['a','b','c'])
    c = placebo_comparisons(placebos, 1., 2.)
    assert c['all']['fraction'] == 1 and c['excluded_failed'] == ['c'] and c['excluded_unavailable'] == ['b']
    assert not placebo_comparisons(placebos, 0., 1.)['screen_usable']


def test_placebos_and_donor_removal_refit():
    p = artificial_panel(); p['C'] = p.A + 3; p['D'] = p.B + 4
    fit = fit_synthetic_control(p.loc[1:12,'Treated'],p.loc[1:12,['A','B','C','D']],13)
    placebos, gaps = placebo_analysis(p, 'Treated', ['A','B','C','D'], 13, list(range(1,13)),list(range(13,25)))
    assert (placebos.donor_count == 3).all() and 'Treated' not in gaps.columns
    # The case-specific window alternatives are intended for annual California data.
    matrix = p.copy(); matrix.index = matrix.index + 1970
    baseline = fit_synthetic_control(matrix.loc[1971:1982,'Treated'],matrix.loc[1971:1982,['A','B','C','D']],1983)
    rows, _ = sensitivity_refits(matrix,'Treated',['A','B','C','D'],list(range(1971,1983)),1983,baseline)
    assert all(f'remove {x}' in rows.index for x in baseline.weights.index[baseline.weights>1e-6])
