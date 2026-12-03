"""Approval-aligned H3 rank analysis from the current private source files."""

from bisect import bisect_right
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from itertools import combinations, permutations
import json
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from .engine import AuditError
from .exports import safe_csv
from .h3_attendance_evidence import load_source
from .h3_no_change import MENU_FIELDS, update_definitions
from .h3_source_analysis import run_specification
from .h3_sources import MENUS, code, date_pair, tracker_measurements
from .io import read_table, read_workbook
from .sequencing import correlation

DRAWS = 60
SEED = 4912026


def documented_starts(tracker, dictionary):
    snapshots, evidence, _ = tracker_measurements(tracker, dictionary)
    raw = read_workbook(tracker[1], positional_sheets=('Sheet1',))['orcca_tracker_v2']
    rows = raw.set_index('_source_row').to_dict('index')
    definitions = read_table(dictionary[1], dictionary[0], sheet='ORCCAT_DD')
    update_definitions(definitions, set(raw.hcs_orc2version.astype(str)), dictionary[0])
    date_fields = definitions[definitions['Field Label'].str.contains('implementation start date', case=False, na=False)]
    supported = set(zip(date_fields.Version.astype(str), date_fields['Variable / Field Name']))
    approval_fields = definitions[definitions['Field Label'].str.contains('action plan approval date', case=False, na=False)]
    defined_approvals = set(zip(approval_fields.Version.astype(str),approval_fields['Variable / Field Name']))
    audit, approval_reports = [], []
    for row in evidence.itertuples():
        menu_id, _, _, _, suffix, _ = MENUS[row.menu]
        prefix = f'hcs_orc2{menu_id}'
        identity = code(rows[row.tracker_row].get(f'{prefix}_{row.slot}'))
        approval_field = f'{prefix}j_{row.slot}'
        if row.menu=='OEND' and identity and (row.version,approval_field) in defined_approvals:
            date = date_pair(rows[row.tracker_row],approval_field)
            if date:
                approval_reports.append((row.county,date))
        accepted = bool(row.start_month and row.start_rule == 'applicable' and row.start_code == '1'
                        and row.start_month <= row.tracker_month
                        and (row.version, f'{prefix}{suffix}_{row.slot}') in supported)
        audit.append(dict(county=row.county, menu=row.menu, slot=row.slot, identity=identity, start=row.start_month,
                          verified=bool(accepted and identity), tracker_row=row.tracker_row))
    if not approval_reports:
        raise AuditError('The supplied Tracker and dictionary have no identifiable OEND action-plan approval dates.')
    approvals = pd.DataFrame(approval_reports,columns=['county','approval_month']).groupby('county',as_index=False).min()
    slots = []
    for (county, menu, slot), reports in pd.DataFrame(audit).groupby(['county','menu','slot']):
        identities = set(reports.identity) - {''}
        dates = set(reports.start.dropna()) - {''}
        verified = reports.loc[reports.verified]
        eligible = len(identities) == len(dates) == 1 and not verified.empty
        slots.append(dict(county=county, menu=menu, slot=slot, dates=' / '.join(sorted(dates)),
                          start=next(iter(dates)) if eligible else None,
                          source_row=int(verified.tracker_row.min()) if eligible else None))
    slots = pd.DataFrame(slots)
    starts = slots.dropna(subset='start').groupby(['county','menu','start']).size().rename('starts').reset_index()

    first_report = snapshots.mediator_month.min()

    def no_change(row):
        source = rows[row.tracker_row]
        global_flag, menu_flag = (code(source.get(key)) for key in ('hcs_orc2b', MENU_FIELDS[row.menu]))
        return (row.mediator_month != first_report and code(source.get('hcs_orc2a')) == '1'
                and (global_flag == '0' and menu_flag != '1' or global_flag == '1' and menu_flag == '0'))

    months = snapshots.copy()
    months['eligible'] = months.listed_slots.gt(0) | pd.Series(
        [no_change(r) for r in months.itertuples()], index=months.index, dtype=bool)
    months = months.merge(starts.rename(columns={'start': 'mediator_month'}),
                          on=['county','menu','mediator_month'], how='left', validate='one_to_one')
    months['starts'] = months.starts.fillna(0).where(months.eligible)
    return approvals, months[['county','menu','mediator_month','starts']], slots


def phases(archive, tracker, dictionary):
    source, metadata = load_source(archive)
    checks = {row['role']: row['sha256'] for row in metadata['inputs']}
    for role, file in [('tracker', tracker), ('dictionary', dictionary)]:
        if checks.get(role) != sha256(file[1]).hexdigest():
            raise AuditError('Tracker and dictionary must match the current reconstruction.')
    approvals, starts, audit = documented_starts(tracker, dictionary)
    model = source.merge(starts, on=['county','menu','mediator_month'], how='left', validate='one_to_one')
    panel = approvals.merge(pd.DataFrame({'phase_month': range(1, 19)}), how='cross')
    period = pd.PeriodIndex(panel.approval_month, freq='M') + panel.phase_month.to_numpy()
    panel['mediator_month'] = period.astype(str)
    panel['attendance_month'] = (period - 1).astype(str)
    panel['outcome_month'] = (period + 1).astype(str)
    source = source[source.menu.eq('OEND')]
    attendance = source[['county', 'attendance_month', 'attendance']].dropna(subset='attendance')
    death = source.loc[source.outcome_available, ['county', 'outcome_month', 'y_lo', 'y_hi', 'population']]
    panel = (panel.merge(attendance, on=['county', 'attendance_month'], how='left', validate='many_to_one')
             .merge(starts.loc[starts.menu.eq('OEND')].drop(columns='menu'),
                    on=['county','mediator_month'], how='left', validate='one_to_one')
             .merge(death, on=['county', 'outcome_month'], how='left', validate='one_to_one'))
    panel = panel.loc[panel.outcome_month.between(*metadata['outcome_window'])]
    return panel, audit, model, metadata


def mortality_rank_envelope(starts, lows, highs, person_months):
    """Enumerate feasible weak county orders without choosing a suppressed count."""
    n = len(starts)
    rates = [frozenset(Fraction(k, int(pop)) for k in range(int(lo), int(hi)+1))
             for lo, hi, pop in zip(lows, highs, person_months, strict=True)]
    x = 2*rankdata(starts) - (n+1)

    @lru_cache(maxsize=None)
    def shared(group):
        return sorted(frozenset.intersection(*(rates[i] for i in group)))

    def orders(remaining, lower):
        if not remaining:
            yield ()
        for size in range(1, len(remaining)+1):
            for group in combinations(remaining, size):
                candidates = shared(group)
                i = bisect_right(candidates, lower)
                if i < len(candidates):
                    for suffix in orders(tuple(x for x in remaining if x not in group), candidates[i]):
                        yield (group, *suffix)

    @lru_cache(maxsize=None)
    def reference(shape):
        ranks = 2*rankdata(np.repeat(np.arange(len(shape)), shape)) - (n+1)
        return ranks, np.sort(np.abs(np.array(list(permutations(ranks))) @ x))

    results = []
    for groups in orders(tuple(range(n)), Fraction(-1)):
        ranks, reference_stats = reference(tuple(map(len, groups)))
        ordered = x[[i for group in groups for i in group]]
        statistic = ordered @ ranks
        norm = np.linalg.norm(ordered)*np.linalg.norm(ranks)
        p = (len(reference_stats)-np.searchsorted(reference_stats, abs(statistic)))/len(reference_stats)
        results.append((statistic/norm if norm else np.nan, p))
    return pd.DataFrame(results, columns=['rho','p_exact'])


def rank_phases(panel):
    earliest = panel.loc[panel.phase_month.between(2, 4)]  # Lagged attendance corresponds to +1 to +3.
    marker = panel.loc[panel.phase_month.between(4, 6)]
    mortality = panel.loc[panel.phase_month.between(6, 8)]  # Next-month deaths correspond to +7 to +9.
    starts = marker.groupby('county').starts.sum(min_count=3).dropna()
    totals = mortality.groupby('county')[['y_lo','y_hi','population']].sum(min_count=3).dropna()
    donors = panel.loc[panel.attendance.notna()]
    coverage = panel[['county','approval_month']].drop_duplicates().set_index('county')
    coverage = coverage.join([starts, earliest.groupby('county').attendance.count().rename('early_observed'),
                              donors.groupby('county').size().rename('donor_months'), totals])
    selected = starts.index.intersection(donors.county.unique()).intersection(
        earliest.groupby('county').size().loc[lambda n: n.eq(3)].index)
    if len(selected) > 8:
        raise AuditError('Exact enumeration supports up to eight counties for this analysis.')

    rng = np.random.default_rng(SEED)
    weights = rng.exponential(size=(DRAWS, len(donors)))
    phase = earliest.loc[earliest.county.isin(selected)]
    replacements = {}
    for row in phase.loc[phase.attendance.isna()].itertuples():
        eligible = donors.county.eq(row.county).to_numpy()
        probs = weights[:, eligible]
        probs /= probs.sum(axis=1)[:, None]
        draw = (probs.cumsum(axis=1) < rng.random((DRAWS, 1))).sum(axis=1)
        replacements[row.Index] = donors.loc[eligible, 'attendance'].to_numpy()[draw]
    results = []
    for i in range(DRAWS if replacements else 1):
        attendance = phase.attendance.copy()
        for index, draws in replacements.items():
            attendance.at[index] = draws[i]
        means = attendance.groupby(phase.county).mean().sort_index()
        res = correlation(means, starts.loc[means.index])
        results.append(dict(draw=i+1, rho=res['rho'], p_exact=res['p_permutation']))
    draws = pd.DataFrame(results, dtype=float)
    mort_counties = selected.intersection(totals.index)
    if len(mort_counties) >= 3:
        death = totals.loc[mort_counties]
        envelope = mortality_rank_envelope(starts.loc[mort_counties], death.y_lo, death.y_hi, death.population)
    else:
        envelope = pd.DataFrame(columns=['rho','p_exact'])
    coverage['first_link'] = coverage.index.isin(selected)
    coverage['second_link'] = coverage.index.isin(mort_counties)
    gaps = earliest.loc[earliest.attendance.isna(), ['county','attendance_month']].reset_index(drop=True)
    return coverage.reset_index(), draws, envelope, gaps


def analyse(archive, tracker, dictionary):
    panel, start_audit, model, source = phases(archive, tracker, dictionary)
    coverage, draws, envelope, gaps = rank_phases(panel)
    early_attendance = panel.loc[panel.phase_month.between(2, 4),
                                 ['county', 'phase_month', 'attendance_month', 'attendance']].copy()
    early_attendance['months_after_approval'] = early_attendance.pop('phase_month') - 1
    early_attendance['donor_estimate'] = early_attendance.attendance.isna() & early_attendance.county.isin(
        coverage.loc[coverage.first_link, 'county'])
    paths = []
    for menu in MENUS:
        diagnostics, estimates, _, _ = run_specification(model,menu,'starts')
        path = next((p for p in estimates if p['term']=='path_product'),{})
        paths.append(dict(menu=menu,counties=diagnostics['counties'],county_months=diagnostics['county_months'],
                          ratio=path.get('estimate'),low=path.get('low'),high=path.get('high'),
                          p_approx=path.get('p_approx'),status=diagnostics.get('inference',diagnostics.get('reason'))))
    paths = pd.DataFrame(paths)
    raw = pd.to_numeric(paths.p_approx)
    ordered = raw.fillna(1).sort_values(kind='stable')
    corrected = np.minimum(1,np.maximum.accumulate(ordered*np.arange(len(paths),0,-1)))
    paths.loc[ordered.index,'p_holm'] = np.where(raw.loc[ordered.index].notna(),corrected,np.nan)
    return dict(coverage=coverage,draws=draws,envelope=envelope,gaps=gaps,start_audit=start_audit,
                paths=paths,source=source,early_attendance=early_attendance)


def download(result, evidence):
    output = BytesIO()
    with ZipFile(output, 'w', ZIP_DEFLATED) as archive:
        for key in ('coverage','draws','envelope','gaps','start_audit','paths'):
            archive.writestr(f'{key}.csv', safe_csv(result[key]))
        archive.writestr('method.json', json.dumps(dict(
            method='County Spearman correlation and exact two-sided permutation',
            phases={'attendance':[1,3], 'OEND_starts':[4,6], 'deaths':[7,9]},
            donors='Same-county bootstrap of observed months in available +0 to +17 attendance history',
            draws=DRAWS, seed=SEED, population_basis='Annual county population used for each month',
            interpretation='Separate association checks. Draw-specific p values are not pooled or independent.',
            source=result['source']), indent=2))
        if evidence:
            archive.writestr('supporting_evidence.json', json.dumps(evidence, ensure_ascii=False, indent=2))
    return output.getvalue()
