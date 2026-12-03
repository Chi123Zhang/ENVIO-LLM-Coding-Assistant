"""Compare H3 attendance lags on the same observed county-months."""

from io import BytesIO
import json
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd

from .engine import AuditError
from .exports import safe_csv
from .h3_source_analysis import CONFIG, run_specification


LAGS = (2, 3)
MEDIATOR_LABELS = {'active_snapshot': 'Active strategies', 'venue_types': 'Venue types'}


def compare_attendance_lags(source_archive):
    with ZipFile(BytesIO(source_archive)) as archive:
        data = pd.read_csv(archive.open('county_month.csv'), dtype={'fips': str})
        metadata = json.load(archive.open('run_metadata.json'))
    if metadata.get('lags') != {'attendance': 2, 'tracker': 1}:
        raise AuditError('Rebuild H3 from sources to establish the attendance and implementation months.')
    lookup = data[['county', 'attendance_month', 'attendance']].drop_duplicates()
    if lookup.duplicated(['county', 'attendance_month']).any():
        raise AuditError('Attendance differs across menus for the same county and month.')
    prepared = data.rename(columns={'attendance': 'attendance_t2', 'attendance_month': 'attendance_month_t2'})
    prepared['attendance_month_t3'] = (pd.PeriodIndex(prepared.outcome_month, freq='M') - 3).astype(str)
    prepared = prepared.merge(lookup.rename(columns={'attendance': 'attendance_t3',
                              'attendance_month': 'attendance_month_t3'}),
                              on=['county', 'attendance_month_t3'], how='left', validate='many_to_one')

    rows, omissions, samples = [], [], []
    for menu in CONFIG['menus']:
        for mediator in CONFIG['mediators']:
            available = prepared.loc[prepared.menu.eq(menu) & prepared[mediator].notna() & prepared.outcome_available]
            matched = available.dropna(subset=['attendance_t2', 'attendance_t3'])
            samples.append(matched[['county', 'outcome_month', 'mediator_month', 'attendance_month_t2',
                                    'attendance_month_t3', 'attendance_t2', 'attendance_t3']]
                           .assign(menu=menu, mediator=mediator))
            for lag in LAGS:
                check, estimates, replicates, _ = run_specification(
                    matched.assign(attendance=matched[f'attendance_t{lag}']), menu, mediator)
                path = next((item for item in estimates if item['term'] == 'path_product'), {})
                product = check.get('a_times_b')
                rows.append(dict(measure=f'{menu} · {MEDIATOR_LABELS[mediator]}', menu=menu,
                    mediator=mediator, attendance_lag=lag,
                    scenario=f'Attendance t−{lag}', counties=check['counties'], county_months=check['county_months'],
                    baseline_eligible=int(available.attendance_t2.notna().sum()),
                    estimate=float(np.exp(product)) if product is not None else None,
                    low=path.get('low'), high=path.get('high'), p_approx=path.get('p_approx'),
                    status=check['point_fit'], diagnostic=check.get('reason', check.get('inference', ''))))
                omissions.extend(dict(rep, attendance_lag=lag) for rep in replicates)
    summary = pd.DataFrame(rows)
    output = BytesIO()
    with ZipFile(output, 'w', ZIP_DEFLATED) as archive:
        archive.writestr('lag_comparison.csv', safe_csv(summary))
        archive.writestr('matched_county_months.csv', safe_csv(pd.concat(samples, ignore_index=True)))
        archive.writestr('delete_county_fits.csv', safe_csv(pd.DataFrame(omissions)))
        archive.writestr('methods.json', json.dumps(dict(classification=metadata['classification'],
            inputs=metadata['inputs'], attendance_lags=LAGS, mediator_lag=1,
            estimate='exp(a × b) per 10 additional recorded attendees', inference=CONFIG['inference'],
            sample='Within each menu and mediator, use county-months with both recorded attendance lags, '
                   'the same implementation measure and the same outcome. Exploratory; p-values are unadjusted.'), indent=2))
    return summary, output.getvalue()
