"""Approval-window and county influence checks for the H5 rate ratio."""

import numpy as np
import pandas as pd
from scipy.stats import t

from .engine import AuditError
from .sequencing_h5 import fit_monthly


H5_CONTRAST = 'H5 between groups, more/fewer'
APPROVAL_WINDOW = 6


def _result(frame, scenario, estimates):
    row = estimates.loc[estimates.contrast.eq(H5_CONTRAST)].iloc[0]
    return dict(scenario=scenario, counties=frame.county.nunique(), county_months=len(frame),
                estimate=row.rate_ratio, low=row.lower_95, high=row.upper_95, p_approx=row.p_value, status='Fitted')


def _fit(frame, scenario, annual_constraints):
    try:
        if frame.empty or frame.more_early.nunique() != 2:
            raise AuditError('Both early-start groups are required.')
        estimates, _ = fit_monthly(frame, annual_constraints=annual_constraints)
        return _result(frame, scenario, estimates)
    except (AuditError, ValueError, ArithmeticError, np.linalg.LinAlgError) as error:
        return dict(scenario=scenario, counties=frame.county.nunique(), county_months=len(frame), status=str(error))


def approval_window(panel, months=APPROVAL_WINDOW):
    elapsed = pd.PeriodIndex(panel.month, freq='M').asi8 - pd.PeriodIndex(panel.approval_month, freq='M').asi8
    return panel.assign(months_from_approval=elapsed).loc[lambda data:
        data.months_from_approval.between(-months, months) & data.months_from_approval.ne(0)]


def robustness(panel, baseline):
    full = _result(panel, 'Full period · model-based interval', baseline)
    omitted = [_fit(panel.loc[panel.county.ne(name)], name, True) for name in sorted(panel.county.unique())]
    influence = pd.DataFrame(omitted, columns=['scenario', 'counties', 'county_months', 'estimate',
                                             'low', 'high', 'p_approx', 'status'])
    group_count = len(influence)
    clustered = dict(full, scenario='Full period · delete-county jackknife', low=None, high=None, p_approx=None,
                     status='Requires three or more counties and every omission to fit.')
    if group_count >= 3 and influence.status.eq('Fitted').all():
        logs = np.log(influence.estimate.to_numpy())
        se = np.sqrt((group_count - 1) / group_count * np.square(logs - logs.mean()).sum())
        if np.isfinite(se) and se > 0:
            value = np.log(full['estimate'])
            margin = t.ppf(.975, group_count - 1) * se
            clustered.update(low=np.exp(value - margin), high=np.exp(value + margin),
                             p_approx=2 * t.sf(abs(value / se), group_count - 1), status='Fitted')
        else:
            clustered['status'] = 'The omission fits do not identify a finite positive jackknife standard error.'

    aligned = approval_window(panel)
    count_by_county = aligned.groupby('county').months_from_approval.nunique()
    window_label = f'{APPROVAL_WINDOW} months before and after · interval counts'
    if len(count_by_county) == group_count and count_by_county.eq(2 * APPROVAL_WINDOW).all():
        short = _fit(aligned, window_label, False)
    else:
        short = dict(scenario=window_label, counties=len(count_by_county), county_months=len(aligned),
                     status='The full approval-aligned window is unavailable for at least one county.')
    full_matched_rules = _fit(panel.loc[panel.month.ne(panel.approval_month)],
                             'Full period excluding approval month · interval counts', False)
    return pd.DataFrame([full, clustered, full_matched_rules, short]), influence
