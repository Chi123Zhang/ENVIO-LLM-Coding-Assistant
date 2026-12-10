"""H2b exploratory analysis from Tracker and a defined county-month outcome."""

import calendar
from io import BytesIO

import numpy as np
from openpyxl import Workbook
import pandas as pd
from scipy.stats import t

from .engine import AuditError, require
from .exports import safe_csv
from .h3_model import fit_interval_poisson
from .h3_sources import BRANCH, CHOICES, MENUS, tracker_measurements
from .io import read_table

LOWER = 'non_opioid_deaths_lower'
UPPER = 'non_opioid_deaths_upper'
OUTCOME_COLUMNS = ('county', 'month', LOWER, UPPER, 'population')
ENDPOINT = 'Fatal drug overdoses with no opioid involvement recorded'
EXPOSURE = 'One additional active Tracker strategy in the previous calendar month'


def _county_key(names):
    return (names.astype(str).str.strip().str.replace(r'\s+County(?:,\s*NY)?$', '', case=False, regex=True)
            .str.split().str.join(' ').str.casefold())


def load_outcome(source):
    rows = read_table(source[1], source[0])
    require(rows, OUTCOME_COLUMNS, 'H2b endpoint CSV')
    if rows.empty or len(rows) > 12000:
        raise AuditError('Supply between 1 and 12,000 county-month outcome rows.')
    rows = rows[[*OUTCOME_COLUMNS, '_source_row']].copy()
    rows['county_key'] = _county_key(rows.county)
    rows['month'] = rows.month.astype(str).str.strip()
    if (rows.county_key.eq('').any() or not rows.month.str.fullmatch(r'[1-9]\d{3}-(0[1-9]|1[0-2])').all()
            or rows.duplicated(['county_key', 'month']).any()):
        raise AuditError('Use nonempty county names, YYYY-MM months and one row per county-month.')
    for field in (LOWER, UPPER, 'population'):
        raw = rows[field].astype(str).str.strip()
        values = pd.to_numeric(raw, errors='coerce')
        valid = np.isfinite(values) & values.between(int(field == 'population'), 2**31 - 1) & values.mod(1).eq(0)
        if (raw.ne('') & ~valid).any():
            raise AuditError(f'Enter whole-number {field} values or leave unknown values blank.')
        rows[field] = values
    if (rows[LOWER].isna().ne(rows[UPPER].isna()).any() or rows[LOWER].gt(rows[UPPER]).any()
            or rows[UPPER].sub(rows[LOWER]).gt(100).any() or rows[UPPER].gt(rows.population).any()):
        raise AuditError('Supply both bounds in increasing order, with width at most 100 and counts at most population.')
    return rows.rename(columns={'_source_row': 'outcome_source_row'})


def strategy_exposure(tracker, dictionary):
    snapshots, _, counties = tracker_measurements(tracker, dictionary)
    values = snapshots.pivot(index=['county', 'mediator_month', 'tracker_row'], columns='menu', values='active_snapshot')
    exposure = values[list(MENUS)].sum(axis=1, min_count=len(MENUS)).rename('active_strategies').reset_index()
    exposure = exposure.rename(columns={'mediator_month': 'tracker_month'})
    exposure['county_key'] = _county_key(exposure.county)
    if exposure.county_key.nunique() != len(counties):
        raise AuditError('Resolve Tracker county names that map to the same H2b county.')
    exposure['month'] = (pd.PeriodIndex(exposure.tracker_month, freq='M') + 1).astype(str)
    return exposure


def _fit(frame):
    time = pd.PeriodIndex(frame.month, freq='M').asi8.astype(float)
    county_effects = pd.get_dummies(frame.county, drop_first=True, dtype=float)
    active = frame.active_strategies - frame.active_strategies.mean()
    design = np.column_stack([np.ones(len(frame)), (time - time.mean()) / 12, county_effects, active])
    if len(frame) <= design.shape[1] or np.linalg.matrix_rank(design) < design.shape[1]:
        raise ValueError('Insufficient within-county strategy variation after adjusting for calendar time.')
    return float(fit_interval_poisson(design, frame[LOWER], frame[UPPER], frame.population)[-1])


def analyse(tracker, dictionary, mortality):
    outcome = load_outcome(mortality)
    exposure = strategy_exposure(tracker, dictionary)
    mapping = exposure[['county_key', 'county']].drop_duplicates()
    selected = outcome[outcome.county_key.isin(mapping.county_key)]
    if selected.empty:
        raise AuditError('No outcome counties match the Tracker county lookup.')
    earliest = max(selected.month.min(), exposure.month.min())
    latest = min(selected.month.max(), exposure.month.max())
    if latest < earliest:
        raise AuditError('The outcome dates do not overlap the calendar months after Tracker reports.')
    months = pd.period_range(earliest, latest, freq='M')
    if len(months) * len(mapping) > 12000:
        raise AuditError('The shared outcome window exceeds 12,000 county-months.')

    panel = mapping.merge(pd.DataFrame({'month': months.astype(str)}), how='cross')
    frame = panel.merge(exposure.drop(columns='county'), on=['county_key', 'month'], how='left', validate='one_to_one')
    frame = frame.merge(selected.drop(columns='county'), on=['county_key', 'month'], how='left', validate='one_to_one')
    frame['tracker_month'] = (pd.PeriodIndex(frame.month, freq='M') - 1).astype(str)
    frame['tracker_available'] = frame.active_strategies.notna()
    frame['outcome_available'] = frame[LOWER].notna() & frame.population.notna()
    frame['included'] = frame.tracker_available & frame.outcome_available
    frame['suppressed_included'] = frame.included & frame[LOWER].lt(frame[UPPER])
    counts = ['tracker_available', 'outcome_available', 'included', 'suppressed_included']
    coverage = frame.groupby('county', as_index=False)[counts].sum()
    model = frame.loc[frame.included]
    summary = dict(counties=int(model.county.nunique()), county_months=len(model), candidate_county_months=len(frame),
                   suppressed_county_months=int(frame.suppressed_included.sum()), first_month=earliest,
                   last_month=latest, rate_ratio=None, ci_low=None, ci_high=None, p_approx=None, status='')
    if summary['counties'] < 3:
        summary['status'] = 'Fewer than three counties have matched Tracker and outcome records.'
        return summary, coverage

    try:
        coefficient = _fit(model)
    except ValueError as error:
        summary['status'] = str(error)
        return summary, coverage
    summary['rate_ratio'] = float(np.exp(coefficient))
    counties = model.county.unique()
    try:
        replicates = np.array([_fit(model[model.county.ne(county)]) for county in counties])
    except ValueError:
        summary['status'] = 'Rate ratio estimated. Inference unavailable because a county-omission refit failed.'
        return summary, coverage
    groups = len(replicates)
    se = np.sqrt((groups - 1) / groups * np.square(replicates - replicates.mean()).sum())
    if not np.isfinite(se) or se <= 0:
        summary['status'] = 'Rate ratio estimated. County-omission fits did not yield a positive standard error.'
        return summary, coverage
    margin = t.ppf(.975, groups - 1) * se
    summary.update(ci_low=float(np.exp(coefficient - margin)), ci_high=float(np.exp(coefficient + margin)),
                   p_approx=float(2 * t.sf(abs(coefficient / se), groups - 1)), status='Exploratory fit completed.')
    return summary, coverage


def demo_inputs():
    """Generate workbook-shaped fixtures and an outcome with a known inverse association."""
    rng = np.random.default_rng(104)
    tracker, dictionary = Workbook(), Workbook()
    reports, definitions = tracker.active, dictionary.active
    reports.title, definitions.title = 'orcca_tracker_v2', 'ORCCAT_DD'
    lookup = tracker.create_sheet('Sheet1')
    lookup.append(['ID', 'County', 'State'])
    fields = ['hcs_orc2record_id', 'redcap_event_name', 'hcs_orc2version']
    definitions.append(['Version', 'Variable / Field Name', 'Field Label', BRANCH, CHOICES])
    slots = []
    for number, start, stop, _, start_date, stop_date in MENUS.values():
        base = 'hcs_orc2' + number
        for slot in range(1, 5):
            names = [f'{base}{suffix}_{slot}' for suffix in ('', start, stop, start_date, stop_date)]
            identity, started, ended, begin, end = names
            fields.extend([identity, started, ended, begin + '_yr', begin + '_mo', end + '_yr', end + '_mo'])
            definitions.append(['DEMO', started, 'Has implementation started?', '', '1, Yes | 0, No'])
            definitions.append(['DEMO', ended, 'Has this strategy been discontinued?', '', '1, Yes | 0, No'])
            slots.append(slot)
    reports.append(fields)
    outcome = []
    for cid in range(1, 7):
        name = f'Demo {cid}'
        lookup.append([cid, name, 'Demo'])
        begins = rng.integers(1, 10, size=len(slots))
        ends = begins + rng.integers(3, 12, size=len(slots))
        population = 100_000 + cid * 5000
        for month in range(1, 13):
            row = [cid, f'{calendar.month_name[month].lower()}_2024_arm_1', 'DEMO']
            for slot, begin, end in zip(slots, begins, ends):
                started, ended = int(begin <= month), int(end <= month)
                row.extend([slot, started, ended, 2024 if started else None, int(begin) if started else None,
                            2024 if ended else None, int(end) if ended else None])
            reports.append(row)
            active = np.count_nonzero((begins <= month) & (month < ends))
            deaths = int(rng.poisson(population / 100_000 * np.exp(3 + cid * .03 + month * .01 - .17 * active)))
            lower, upper = (1, 9) if 1 <= deaths <= 9 and (cid + month) % 2 == 0 else (deaths, deaths)
            outcome.append((name, str(pd.Period(f'2024-{month:02d}', freq='M') + 1), lower, upper, population))
    files = []
    for role, workbook in [('tracker', tracker), ('dictionary', dictionary)]:
        stream = BytesIO()
        workbook.save(stream)
        files.append((f'synthetic_{role}.xlsx', stream.getvalue()))
    return (*files, ('synthetic_h2b.csv', safe_csv(pd.DataFrame(outcome, columns=OUTCOME_COLUMNS))))
