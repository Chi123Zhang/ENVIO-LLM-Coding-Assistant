"""County-level comparisons and sensitivity checks for H1d."""

from itertools import product
from math import prod

import pandas as pd

from .sequencing import correlation


BASELINE = 'months_to_90pct_peak'
EXPLICIT = 'explicit_rule_first_observed_90pct_of_baseline_peak'
OPENING = 'november_share_of_peak'
EARLY_WINDOW = 'documented_starts_post_months_1_to_3'
LATE_WINDOW = 'documented_starts_post_months_4_to_6'
SENSITIVITY_ENDPOINTS = (BASELINE, EXPLICIT, LATE_WINDOW)
EXPLORATORY_ENDPOINTS = (OPENING, EARLY_WINDOW, LATE_WINDOW)
MEASURES = {
    BASELINE: 'Time to 90% of baseline peak (months)',
    EXPLICIT: 'First explicit observation at the same threshold (months)',
    OPENING: 'Opening share of own peak (%)',
    EARLY_WINDOW: 'Documented starts, months +1 to +3',
    LATE_WINDOW: 'Documented starts, months +4 to +6',
}
MAX_ASSIGNMENTS = 256


def _comparison(data, endpoint):
    known = data.dropna(subset=['pct_early', endpoint])
    return dict(endpoint=endpoint,
                median_higher_early=known.loc[known.more_early, endpoint].median(),
                median_lower_early=known.loc[~known.more_early, endpoint].median(),
                **correlation(known.pct_early, known[endpoint]))


def _fixed_window_checks(county, audit):
    known = audit.groupby(['county', 'slot'], as_index=False).agg(
        identities=('strategy_code', 'nunique'), months=('implementation_month', 'nunique'),
        start=('implementation_month', 'first'))
    known = known.loc[known.identities.eq(1) & known.months.eq(1), ['county', 'start']]
    known = known.merge(county[['county', 'approval_month']], on='county').dropna()
    start = pd.PeriodIndex(known.start, freq='M')
    approval = pd.PeriodIndex(known.approval_month, freq='M')
    remaining = known.loc[start.asi8 - approval.asi8 >= 4].groupby('county').size()
    eligible = county.dropna(subset=['approval_month'])
    dates = pd.PeriodIndex(eligible.approval_month, freq='M')
    checks = county.assign(
        late_share_of_listed=100 * county[LATE_WINDOW] / county.strategies.where(county.strategies.gt(0)),
        late_share_of_remaining=100 * county[LATE_WINDOW] / county.county.map(remaining),
    )
    labels = {'late_share_of_listed': 'Late starts as a share of listed strategies (%)',
              'late_share_of_remaining': 'Late starts as a share of known dates still at risk (%)'}
    if len(dates) == len(county) and dates.max() + 4 <= dates.min() + 6:
        first, last = dates.max() + 4, dates.min() + 6
        overlap = known.loc[(first <= start) & (start <= last)].groupby('county').size()
        checks['common_calendar_starts'] = checks.county.map(overlap).fillna(0).astype(int)
        labels['common_calendar_starts'] = f'Documented starts in common calendar window ({first} to {last})'
    return pd.DataFrame([dict(measure=label, **_comparison(checks, metric)) for metric, label in labels.items()])


def statistics(county, audit):
    comparisons = pd.DataFrame([dict(measure=label, **_comparison(county, endpoint))
                                for endpoint, label in MEASURES.items()])
    comparisons['p_holm_exact'] = float('nan')
    # Retain the whole family. An unavailable test contributes a p of one to
    # the adjustment for the other endpoints and stays blank in its own row.
    family = comparisons.loc[comparisons.endpoint.isin(EXPLORATORY_ENDPOINTS), 'p_permutation']
    running = 0.0
    for rank, (index, p_value) in enumerate(family.fillna(1).sort_values().items()):
        running = max(running, min(1.0, (len(family) - rank) * p_value))
        if pd.notna(family.loc[index]):
            comparisons.loc[index, 'p_holm_exact'] = running

    omissions = [('All counties', county), *((name, county.loc[county.county.ne(name)]) for name in county.county)]
    sensitivity = pd.DataFrame([dict(omitted_county=omitted, measure=MEASURES[endpoint], **_comparison(data, endpoint))
                                for omitted, data in omissions for endpoint in SENSITIVITY_ENDPOINTS])

    eligible = county.dropna(subset=['pct_early', LATE_WINDOW])
    options = [range(int(n) + 1) for n in eligible.slots_with_unresolved_identity_or_date]
    assignments = prod(len(additions) for additions in options)
    bounds = []
    if len(eligible) >= 3 and assignments <= MAX_ASSIGNMENTS:
        for additions in product(*options):
            result = correlation(eligible.pct_early, eligible[LATE_WINDOW] + list(additions))
            bounds.append(dict(additions='; '.join(f'{name}: +{n}' for name, n in zip(eligible.county, additions) if n),
                               **result))
    return dict(h1d_statistical_comparison=comparisons, h1d_county_sensitivity=sensitivity,
                h1d_fixed_window_checks=_fixed_window_checks(county, audit),
                h1d_unresolved_start_sensitivity=pd.DataFrame(bounds,
                    columns=['additions', 'counties', 'rho', 'p_approx', 'p_permutation'])), assignments
