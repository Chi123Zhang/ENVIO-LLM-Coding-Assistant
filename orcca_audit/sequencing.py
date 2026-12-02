"""H1d and H5 sequencing from original Tracker and CDC exports."""

from collections import defaultdict
from hashlib import sha256
from io import BytesIO
from itertools import permutations
from zipfile import ZIP_DEFLATED, ZipFile
import json
import re

import numpy as np
import pandas as pd
from openpyxl.utils import get_column_letter
from scipy.stats import rankdata, spearmanr

from .adapters import event_month
from .engine import AuditError, require
from .exports import safe_csv
from .h3_no_change import update_definitions
from .h3_sources import CHOICES, code, date_pair, tracker_measurements
from .io import read_table, read_workbook
from .sequencing_h5 import fit_monthly, load_annual, monthly_panel

PERIODS = pd.period_range('2020-11', '2022-05', freq='M').astype(str)
PREFIX = 'hcs_orc209'


def correlation(x, y):
    n = len(x)
    result = dict(counties=n, rho=None, p_approx=None, p_permutation=None)
    if n < 3 or len(set(x)) < 2 or len(set(y)) < 2:
        return result
    stat = spearmanr(x, y)
    result.update(rho=float(stat.statistic), p_approx=float(stat.pvalue))
    if n <= 8:
        # Doubled average ranks give exact comparison of dot products, including ties.
        rx, ry = (2 * rankdata(v).astype(float) - (n + 1) for v in (x, y))
        observed = abs(rx @ ry)
        permuted = np.array(list(permutations(ry))) @ rx
        result['p_permutation'] = float(np.mean(np.abs(permuted) >= observed))
    return result


def _slot_records(raw):
    for slot in range(1, 31):
        fields = {stem: f'{PREFIX}{stem}_{slot}' for stem in ('', 'b', 'j', 'o', 'l', 'v')}
        strategy = code(raw.get(fields['']))
        if strategy:
            yield slot, strategy, fields


def h1d(tracker, dictionary):
    sheets = read_workbook(tracker[1], positional_sheets=('Sheet1',))
    if not {'orcca_tracker_v2', 'Sheet1'} <= sheets.keys():
        raise AuditError('Tracker requires the original worksheet and county lookup.')
    raw, lookup = sheets['orcca_tracker_v2'], sheets['Sheet1']
    require(raw, ['hcs_orc2record_id', 'redcap_event_name', 'hcs_orc2version', PREFIX+'_1', PREFIX+'b_1'],
            'Tracker')
    if lookup.shape[1] < 3 or lookup.iloc[:, 0].duplicated().any():
        raise AuditError('Tracker county lookup requires unique identifiers.')
    mapping = dict(zip(lookup.iloc[:, 0], lookup.iloc[:, 1]))
    headings = {field: get_column_letter(i) for i, field in enumerate(raw.columns, 1)}
    snapshots, _, _ = tracker_measurements(tracker, dictionary)
    strict = snapshots[snapshots.menu.eq('OEND')].set_index(['county', 'mediator_month'])
    dd = read_table(dictionary[1], dictionary[0], sheet='ORCCAT_DD')
    versions = set(raw.hcs_orc2version.astype(str))
    definitions = dd.set_index(['Version', 'Variable / Field Name'])['Field Label'].to_dict()
    sequencing_choices = {
        (str(row['Version']), row['Variable / Field Name']): {
            key: label.strip() for key, label in re.findall(r'(?:^|\|)\s*(\d+)\s*,\s*([^|]+)', str(row[CHOICES]))
        }
        for row in dd.loc[dd['Variable / Field Name'].str.fullmatch(PREFIX + r'[cd]?_\d+', na=False)].to_dict('records')
    }
    if any('fast-track' not in str(definitions.get((version, PREFIX+'b_1'), '')).lower() for version in versions):
        raise AuditError('Version-specific definitions for the OEND early-start field could not be established.')
    update_definitions(dd, versions, dictionary[0])
    reports, slots = defaultdict(dict), defaultdict(lambda: defaultdict(list))
    for row in raw.to_dict('records'):
        month = event_month(row['redcap_event_name'])
        if month not in PERIODS:
            continue
        county = str(mapping[row['hcs_orc2record_id']]).strip()
        line = int(row['_source_row'])
        snapshot = strict.loc[county, month]
        baseline_active = sum(
            code(row.get(f'{PREFIX}l_{slot}')) == '1' and code(row.get(f'{PREFIX}v_{slot}')) != '1'
            for slot in range(1, 31)
        )
        global_change, menu_change, plan = (code(row.get(k)) for k in ('hcs_orc2b', 'hcs_orc2b1', 'hcs_orc2a'))
        no_change = (plan == '1' and month != PERIODS[0] and
                     ((global_change == '0' and menu_change != '1') or
                      (global_change == '1' and menu_change == '0')))
        reports[county][month] = dict(baseline=baseline_active, strict=snapshot.active_snapshot,
                                      no_change=no_change, empty_slots=snapshot.listed_slots == 0, tracker_row=line)
        for slot, strategy, fields in _slot_records(row):
            approval, start = (date_pair(row, fields[name]) or None for name in ('j', 'o'))
            early = code(row.get(fields['b']))
            version = str(row['hcs_orc2version'])
            sector_field, venue_field = f'{PREFIX}c_{slot}', f'{PREFIX}d_{slot}'
            strategy_label = sequencing_choices.get((version, fields['']), {}).get(strategy, '')
            sector = sequencing_choices.get((version, sector_field), {}).get(code(row.get(sector_field)), '')
            venue = sequencing_choices.get((version, venue_field), {}).get(code(row.get(venue_field)), '')
            other_venue = row.get(f'{PREFIX}e_{slot}')
            if venue.casefold() == 'other' and isinstance(other_venue, str) and other_venue.strip():
                venue = other_venue.strip()
            description = row.get(f'{PREFIX}n_{slot}')
            dates_agree = None if approval is None or start is None or start == approval or early not in {'0', '1'} else (
                (start < approval) == (early == '1'))
            slots[county][slot].append(dict(county=county, month=month, slot=slot, strategy_code=strategy,
                strategy_label=strategy_label, sector=sector, venue=venue,
                strategy_description=description if isinstance(description, str) else '',
                tracker_row=line, early_code=early, approval_month=approval, implementation_month=start,
                date_comparison_agrees=dates_agree, early_cell=f"{headings[fields['b']]}{line}" if fields['b'] in headings else '',
                approval_field=fields['j'], implementation_field=fields['o']))
    counties, trajectory, audit = [], [], []
    for county, history in sorted(reports.items()):
        strategy_slots = slots[county]
        if not strategy_slots:
            continue
        early = sum(any(record['early_code']=='1' for record in group) for group in strategy_slots.values())
        records = [record for group in strategy_slots.values() for record in group]
        audit.extend(records)
        approval = min((r['approval_month'] for r in records if r['approval_month']), default=None)
        baseline, strict_value = None, None
        values, strict_values = [], []
        for month in PERIODS:
            report = history.get(month)
            if report is None:
                strict_value = None
                strict_basis = 'Unknown'
            else:
                baseline = report['baseline']
                if pd.notna(report['strict']):
                    strict_value, strict_basis = int(report['strict']), 'Recorded'
                elif report['no_change'] and report['empty_slots'] and strict_value is not None:
                    strict_basis = 'Explicit no change'
                else:
                    strict_value, strict_basis = None, 'Unknown'
            values.append(baseline)
            strict_values.append(strict_value)
            trajectory.append(dict(county=county, month=month, baseline_active=baseline, explicit_rule_active=strict_value,
                baseline_basis='Recorded month' if report else 'Carried missing month' if baseline is not None else 'Unknown',
                explicit_rule_basis=strict_basis, tracker_row=report['tracker_row'] if report else None))
        peak = max((v for v in values if v is not None), default=0)
        strict_peak = max((v for v in strict_values if v is not None), default=None)
        known_starts, unresolved_dates = [], 0
        for group in strategy_slots.values():
            identities = {r['strategy_code'] for r in group}
            dates = {r['implementation_month'] for r in group if r['implementation_month']}
            if len(identities) == len(dates) == 1:
                known_starts.extend(dates)
            else:
                unresolved_dates += 1
        period = pd.Period(approval, freq='M') if approval else None
        first_three = (sum(str(period) < start <= str(period + 3) for start in known_starts)
                       if period is not None else None)
        later_three = (sum(str(period + 3) < start <= str(period + 6) for start in known_starts)
                       if period is not None else None)
        counties.append(dict(county=county, strategies=len(strategy_slots), early=early,
            pct_early=100 * early / len(strategy_slots), more_early=2 * early >= len(strategy_slots),
            approval_month=approval, peak=peak, november_active=values[0],
            november_share_of_peak=100 * values[0] / peak if peak and values[0] is not None else None,
            months_to_90pct_peak=next((i for i, v in enumerate(values) if peak and v is not None and 10*v >= 9*peak), None),
            explicit_rule_months=sum(v is not None for v in strict_values), explicit_rule_observed_peak=strict_peak,
            explicit_rule_first_observed_90pct_of_baseline_peak=next(
                (i for i, v in enumerate(strict_values) if peak and v is not None and 10*v >= 9*peak), None),
            documented_starts_post_months_1_to_3=first_three, documented_starts_post_months_4_to_6=later_three,
            slots_with_unresolved_identity_or_date=unresolved_dates))
    if len(counties) < 2:
        raise AuditError('Sequencing needs OEND strategy records in multiple counties, November 2020–May 2022.')
    return pd.DataFrame(counties), pd.DataFrame(trajectory), pd.DataFrame(audit)


def analyse(files):
    county, trajectory, audit = h1d(files['tracker'], files['dictionary'])
    complete = county.dropna(subset=['months_to_90pct_peak'])
    meta = dict(inputs={role: dict(file=pair[0], sha256=sha256(pair[1]).hexdigest())
                        for role, pair in files.items()},
                tracker_window=[PERIODS[0], PERIODS[-1]],
                h1d=correlation(complete.pct_early, complete.months_to_90pct_peak),
                annual=None, annual_error=None, monthly=None, monthly_error=None, sensitivity_error=None)
    tables = {'h1d_counties': county, 'h1d_monthly_trajectories': trajectory, 'h1d_slot_source_audit': audit}
    groups = county.groupby('more_early', as_index=False).agg(
        counties=('county', 'size'),
        median_months_to_90pct=('months_to_90pct_peak', 'median'),
        min_november_share=('november_share_of_peak', 'min'),
        max_november_share=('november_share_of_peak', 'max'))
    tables['h1d_groups'] = groups
    if 'annual' in files:
        try:
            annual = load_annual(files['annual'], county.county)
        except (AuditError, ValueError) as error:
            meta['annual_error'] = str(error)
            return meta, tables
        rates = annual.pivot(index='county', columns='year', values='rate_per_100k')
        annual_summary = county[['county', 'pct_early', 'more_early']].merge(rates, on='county', validate='one_to_one')
        annual_summary['change_pct'] = ((annual_summary[['2021', '2022']].mean(axis=1, skipna=False)
                                         / annual_summary['2020'].where(annual_summary['2020'].gt(0))) - 1) * 100
        included = annual_summary.dropna(subset=['change_pct'])
        meta['annual'] = correlation(included.pct_early, included.change_pct)
        tables['h5_annual_groups'] = included.groupby('more_early', as_index=False).agg(
            counties=('county', 'size'), median_change_pct=('change_pct', 'median'))
        tables['h5_annual'] = annual_summary
        tables['h5_annual_source'] = annual
        if 'monthly' in files:
            try:
                panel = monthly_panel(files['monthly'], annual, county)
                tables['h5_monthly_input_bounds'] = panel
                estimates, details = fit_monthly(panel)
                tables['h5_monthly_contrasts'] = estimates
                meta['monthly'] = details
                try:
                    sensitivity, details = fit_monthly(panel, annual_constraints=False)
                    tables['h5_monthly_interval_only'] = sensitivity
                    meta['monthly_interval_only'] = details
                except AuditError as error:
                    meta['sensitivity_error'] = str(error)
            except AuditError as error:
                meta['monthly_error'] = str(error)
    return meta, tables


def bundle(meta, tables):
    out = BytesIO()
    with ZipFile(out, 'w', ZIP_DEFLATED) as archive:
        archive.writestr('methods.json', json.dumps(meta, indent=2, allow_nan=False))
        for name, frame in tables.items():
            archive.writestr(name + '.csv', safe_csv(frame))
        archive.writestr('README.txt',
            'H1d/H5 source reconstruction. Only original Tracker, dictionary and CDC exports enter the analysis.\n'
            'H1d baseline counts started and not explicitly discontinued. Missing Tracker months use the most '
            'recent report. The explicit-rule series requires established states and evidence of no change.\n'
            'Fixed windows count documented starts only where a slot has consistent strategy identity and one '
            'recorded start month. Unknowns may make those counts underestimates.\n'
            'H5 uses a population offset, county effects, standardized log sum of monthly deaths in Bronx, Kings, '
            'New York and Queens, post-approval, and its interaction with at least 50% early starts. The interaction '
            'tests the between-group difference. Suppressed counts contribute likelihood over 1–9 with feasible '
            'annual sums. The second fit omits annual constraints. Intervals are model-based Wald intervals.\n'
            'These analyses are exploratory. The CDC query definitions need verification and the OEND measure '
            'captures one aspect of sequencing. County-months are repeated observations within counties.\n')
    return out.getvalue()
