"""Private source reconstruction for OEND sequencing."""

from hashlib import sha256

import pandas as pd
import streamlit as st

from .engine import AuditError
from .exports import safe_csv
from .h3_attendance_evidence import parse_pdf
from .h3_evidence_memory import cached_search
from .sequencing import analyse, bundle


def _correlation(result):
    if result['rho'] is None:
        return 'Rank correlation unavailable for these records.'
    exact = result['p_permutation']
    permutation = f' · Two-sided permutation p {exact:.4f}' if exact is not None else ''
    return (f"{result['counties']} counties · Spearman ρ {result['rho']:.3f} · "
            f"Approximate p {result['p_approx']:.4f}{permutation}")


FILES = (
    ('tracker', 'Sequencing Tracker workbook', ['xlsx']),
    ('dictionary', 'Sequencing REDCap dictionary', ['xlsx']),
    ('annual', 'Sequencing CDC annual table (H5)', ['csv', 'tsv', 'xls', 'xlsx']),
    ('monthly', 'Sequencing CDC monthly table (H5)', ['csv', 'tsv', 'xls', 'xlsx']),
)


def _forget_upload(role):
    st.session_state.get('sequencing_uploads', {}).pop(role, None)
    if role in {'tracker', 'dictionary', 'meetings'}:
        st.session_state.pop('sequencing_evidence', None)
    if role in {'tracker', 'dictionary'}:
        st.session_state.pop('sequencing_h1d_result', None)
    if role != 'meetings':
        st.session_state.pop('sequencing_h5_result', None)


def _remember_upload(role, key, multiple):
    _forget_upload(role)
    uploaded = st.session_state.get(key)
    files = uploaded if multiple else [uploaded] if uploaded is not None else []
    if multiple and (len(files) > 20 or sum(f.size for f in files) > 100 * 1024 * 1024):
        return
    if files:
        st.session_state.setdefault('sequencing_uploads', {})[role] = [(f.name, f.getvalue()) for f in files]


def _upload(role, label, types, *, multiple=False):
    key = f"sequencing_{role}_{st.session_state.get('sequencing_epoch', 0)}"
    widget = st.file_uploader(label, type=types, accept_multiple_files=multiple, key=key,
                              on_change=_remember_upload, args=(role, key, multiple))
    saved = st.session_state.get('sequencing_uploads', {}).get(role, [])
    if not widget and saved:
        st.caption(f'{len(saved)} meeting PDFs retained' if multiple else f'Retained: {saved[0][0]}')
        st.button(f'Remove retained {label.lower()}', key=f'{key}_remove', on_click=_forget_upload, args=(role,))
    return saved


def _clear():
    for key in ('sequencing_h1d_result', 'sequencing_h5_result', 'sequencing_uploads',
                'sequencing_evidence', 'sequencing_evidence_memory'):
        st.session_state.pop(key, None)
    st.session_state['sequencing_epoch'] = st.session_state.get('sequencing_epoch', 0) + 1


def _render_evidence(counties, run_key):
    with st.expander('Find meeting evidence for strategy dates'):
        st.caption('Search meeting PDFs by county and optional month. Review the cited passage before reconciling dates.')
        matches = _upload('meetings', 'Sequencing meeting PDFs', ['pdf'], multiple=True)
        previous = st.session_state.get('sequencing_evidence')
        saved_scope = previous[0] if previous and previous[0][0] == run_key else None
        saved_county = saved_scope[1] if saved_scope and saved_scope[1] in counties else counties[0]
        county = st.selectbox('Evidence county', counties, index=counties.index(saved_county), key='sequencing_county')
        month = st.text_input('Meeting month filter (YYYY-MM, optional)', value=saved_scope[2] if saved_scope else '',
                              key='sequencing_evidence_month')
        search_text = st.text_input('Evidence query', value=saved_scope[3] if saved_scope else
                                    'naloxone distribution strategy launched began stopped discontinued',
                                    key='sequencing_query')
        key = (run_key, county, month, search_text, tuple((n, sha256(b).hexdigest()) for n, b in matches))
        if previous and previous[0] != key:
            previous = None
        uploaded = st.session_state.get(f"sequencing_meetings_{st.session_state.get('sequencing_epoch', 0)}", [])
        if uploaded and (len(uploaded) > 20 or sum(f.size for f in uploaded) > 100 * 1024 * 1024):
            st.error('Select up to 20 relevant meetings, at most 100 MB total.')
        if st.button('Retrieve sequencing evidence', disabled=not matches or not search_text.strip()):
            st.session_state.pop('sequencing_evidence', None)
            previous = None
            with st.spinner('Finding original passages…'):
                docs, inventory = {}, []
                for name, raw in matches:
                    try:
                        parsed = parse_pdf(name, raw, counties)
                        scoped = [doc for doc in parsed if doc['county'] == county and (not month or doc['month'] == month)]
                        inventory.append(dict(file=name, status='In scope' if scoped else 'No text in scope'))
                        docs.update((doc['chunk_id'], doc) for doc in scoped)
                    except Exception as error:
                        inventory.append(dict(file=name, status='Excluded', reason=str(error)[:160]))
                result = cached_search(search_text, list(docs.values()),
                                       st.session_state.setdefault('sequencing_evidence_memory', {}), backend='bm25')
                previous = key, inventory, result
                st.session_state['sequencing_evidence'] = previous
        if previous:
            _, inventory, result = previous
            st.dataframe(pd.DataFrame(inventory), hide_index=True)
            st.write(f"{len(result['citations'])} source passages")
            for passage in result['citations']:
                st.write(f"{passage['source_file']} · page {passage['page']} · line {passage['line_start']}")
                st.text(passage['text'])
            if result['citations']:
                st.download_button('Download sequencing evidence (CSV)', safe_csv(result['citations']),
                                   'sequencing_evidence.csv', 'text/csv')


def render(private, *, hypothesis):
    deployment = hypothesis == 'h1d'
    label = 'H1d' if deployment else 'H5'
    st.title('H1d Strategy Deployment' if deployment else 'H5 Mortality Outcomes')
    st.write('Compare early OEND rollout and time to peak deployment across counties.' if deployment
             else 'Compare changes in county death rates before and after approval by early-start group.')
    if not private:
        st.info('Original-data analysis is available in the private research workspace.')
        return
    st.caption('Tracker and dictionary uploads can be reused between H1d and H5 in this browser session.')

    state_key = f'sequencing_{hypothesis}_result'
    stored = st.session_state.get(state_key)
    files = {}
    with st.expander('Original study files', expanded=stored is None):
        tracker_column, second_column = st.columns(2)
        if deployment:
            for column, (role, name, types) in zip((tracker_column, second_column), FILES[:2]):
                with column:
                    if uploaded := _upload(role, name, types):
                        files[role] = uploaded[0]
        else:
            with tracker_column:
                st.markdown('**Tracker and dictionary**')
                for role, name, types in FILES[:2]:
                    if uploaded := _upload(role, name, types):
                        files[role] = uploaded[0]
            with second_column:
                st.markdown('**CDC mortality exports**')
                for role, name, types in FILES[2:]:
                    if uploaded := _upload(role, name, types):
                        files[role] = uploaded[0]
            st.caption('The annual table supports the annual comparison. Add the monthly table for the monthly model.')
    fingerprint = tuple((role, name, sha256(raw).hexdigest()) for role, (name, raw) in files.items())
    if stored and stored[0] != fingerprint:
        st.session_state.pop(state_key, None)
        stored = None
    required = {'tracker', 'dictionary'} if deployment else {'tracker', 'dictionary', 'annual'}
    run, reset = st.columns([3, 2])
    if run.button(f'Run {label} from original sources', type='primary', key=f'{hypothesis}_run',
                  disabled=not required <= files.keys()):
        st.session_state.pop(state_key, None)
        stored = None
        try:
            with st.spinner(f'Running {label}…'):
                st.session_state[state_key] = fingerprint, analyse(files)
                st.rerun()
        except (ValueError, KeyError, ArithmeticError) as error:
            st.error(str(error))
    if st.session_state.get('sequencing_uploads'):
        reset.button('Clear H1d and H5 session', on_click=_clear)
    if not stored:
        return

    meta, tables = stored[1]
    st.download_button(f'Download {label} source report', bundle(meta, tables),
                       f'orcca_{hypothesis}_sequencing.zip', 'application/zip')
    if deployment:
        _render_h1d(meta, tables)
        _render_evidence(tables['h1d_counties'].county.tolist(), fingerprint)
    else:
        _render_h5(meta, tables)


def _render_h1d(meta, tables):
    county = tables['h1d_counties']
    st.markdown('**H1d · Early deployment and time to 90% of peak**')
    st.write(_correlation(meta['h1d']))
    groups = tables['h1d_groups'].assign(
        more_early=lambda frame: frame.more_early.map({True: 'At least 50% early', False: 'Below 50% early'}))
    st.dataframe(groups.rename(columns={
        'more_early': 'Early-start group', 'counties': 'Counties',
        'median_months_to_90pct': 'Median months to 90% of peak',
        'min_november_share': 'Initial share of peak, low (%)',
        'max_november_share': 'Initial share of peak, high (%)',
    }), hide_index=True)
    with st.expander('County results and fixed-window strategy starts'):
        st.dataframe(county, hide_index=True)
    st.caption('The baseline carries the latest report through unreported months. The comparison uses '
               'recorded statuses and permits carry-forward only for explicit no-change reports. '
               'Documented starts in fixed windows exclude slots with conflicting identities or dates.')
    with st.expander('County trajectories and date checks'):
        choice = st.selectbox('Trajectory county', county.county)
        trajectory = tables['h1d_monthly_trajectories'].query('county == @choice')
        st.line_chart(trajectory, x='month', y=['baseline_active', 'explicit_rule_active'])
        st.dataframe(trajectory, hide_index=True)
        audit = tables['h1d_slot_source_audit']
        st.dataframe(audit[audit.county.eq(choice) & audit.date_comparison_agrees.eq(False)], hide_index=True)
        st.caption('Date checks compare reported start and approval months. Month ties cannot establish day-level order.')


def _render_h5(meta, tables):
    if not (meta['annual'] or meta.get('annual_error')):
        st.info('Add the annual CDC table and rerun to see H5 results.')
    if meta.get('annual_error'):
        st.error('H5 annual inputs: ' + meta['annual_error'])
    if meta['annual']:
        st.markdown('**H5 · Annual death-rate change**')
        st.write(_correlation(meta['annual']))
        groups = tables['h5_annual_groups'].assign(
            more_early=lambda frame: frame.more_early.map({True: 'At least 50% early', False: 'Below 50% early'}))
        st.dataframe(groups.rename(columns={
            'more_early': 'Early-start group', 'counties': 'Counties', 'median_change_pct': 'Median rate change (%)',
        }), hide_index=True)
        with st.expander('Annual rates and suppressed years'):
            st.dataframe(tables['h5_annual'], hide_index=True)
    if meta['monthly_error']:
        st.error('H5 monthly model: ' + meta['monthly_error'])
    if meta['monthly']:
        st.markdown('**H5 · Monthly death-rate contrasts**')
        st.caption(f"{meta['monthly']['county_months']} county-months · {meta['monthly']['counties']} counties. "
                   'The between-group row tests whether the changes differ. Group-specific rows describe each group.')
        columns = {
            'contrast': 'Comparison', 'rate_ratio': 'Rate ratio', 'lower_95': '95% CI lower',
            'upper_95': '95% CI upper', 'p_value': 'p-value',
        }
        st.dataframe(tables['h5_monthly_contrasts'].rename(columns=columns), hide_index=True,
                     column_config={label: st.column_config.NumberColumn(format='%.4f')
                                    for label in list(columns.values())[1:]})
        with st.expander('Sensitivity to annual count constraints'):
            if meta['sensitivity_error']:
                st.info(meta['sensitivity_error'])
            else:
                st.dataframe(tables['h5_monthly_interval_only'], hide_index=True)
        st.caption('These are exploratory Wald intervals from the count likelihood. Confirm the endpoint filters '
                   'in the original CDC query before assigning the counts an overdose definition.')
        st.download_button('Download H5 p-values and intervals (CSV)', safe_csv(tables['h5_monthly_contrasts']),
                           'h5_monthly_contrasts.csv', 'text/csv')
