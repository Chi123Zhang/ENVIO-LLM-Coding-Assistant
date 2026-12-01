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


def _render_evidence(counties, run_key):
    with st.expander('Find meeting evidence for strategy dates'):
        st.caption('Search meeting PDFs by county and optional month. Review the cited passage before reconciling dates.')
        epoch = st.session_state.get('sequencing_epoch', 0)
        uploads = st.file_uploader('Sequencing meeting PDFs', type=['pdf'], accept_multiple_files=True,
                                   key=f'sequencing_pdf_{epoch}')
        county = st.selectbox('Evidence county', counties)
        month = st.text_input('Meeting month filter (YYYY-MM, optional)')
        search_text = st.text_input('Evidence query', 'naloxone distribution strategy launched began stopped discontinued')
        matches = [(f.name, f.getvalue()) for f in uploads]
        key = (run_key, county, month, search_text, tuple((n, sha256(b).hexdigest()) for n, b in matches))
        previous = st.session_state.get('sequencing_evidence')
        if previous and previous[0] != key:
            st.session_state.pop('sequencing_evidence', None)
            previous = None
        if st.button('Retrieve sequencing evidence', disabled=not matches or not search_text.strip()):
            st.session_state.pop('sequencing_evidence', None)
            previous = None
            if len(matches) > 20 or sum(len(b) for _, b in matches) > 100 * 1024 * 1024:
                st.error('Select up to 20 relevant meetings, at most 100 MB total.')
                return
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


def render(private):
    st.subheader('H1d and H5 · OEND sequencing')
    if not private:
        st.info('Original-data sequencing is available in the private research workspace.')
        return
    st.write('Rebuild county strategy timelines from ORCCA Tracker. Add the CDC exports to examine later death counts.')
    epoch = st.session_state.get('sequencing_epoch', 0)
    files = {}
    for role, label, types in [
        ('tracker', 'Sequencing Tracker workbook', ['xlsx']),
        ('dictionary', 'Sequencing REDCap dictionary', ['xlsx']),
        ('annual', 'Sequencing CDC annual table (H5)', ['csv', 'tsv', 'xls', 'xlsx']),
        ('monthly', 'Sequencing CDC monthly table (H5)', ['csv', 'tsv', 'xls', 'xlsx']),
    ]:
        file = st.file_uploader(label, type=types, key=f'sequencing_{role}_{epoch}')
        if file:
            files[role] = (file.name, file.getvalue())
    if 'monthly' in files and 'annual' not in files:
        st.info('Add the annual CDC table for the monthly population offset and count constraints.')
    fingerprint = tuple((role, name, sha256(raw).hexdigest()) for role, (name, raw) in files.items())
    stored = st.session_state.get('sequencing_result')
    if stored and stored[0] != fingerprint:
        st.session_state.pop('sequencing_result', None)
        stored = None
    if st.button('Run H1d / H5 from original sources', key='sequencing_run',
                 disabled=not {'tracker', 'dictionary'} <= files.keys()):
        st.session_state.pop('sequencing_result', None)
        stored = None
        try:
            with st.spinner('Rebuilding strategy timelines and fitting supplied mortality records…'):
                stored = fingerprint, analyse(files)
                st.session_state['sequencing_result'] = stored
        except (ValueError, KeyError, ArithmeticError) as error:
            st.error(str(error))
    if not stored:
        return
    meta, tables = stored[1]
    county = tables['h1d_counties']
    st.markdown('**H1d · Early deployment and time to 90% of peak**')
    st.write(_correlation(meta['h1d']))
    st.dataframe(tables['h1d_groups'], hide_index=True)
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
    if meta.get('annual_error'):
        st.error('H5 annual inputs: ' + meta['annual_error'])
    if meta['annual']:
        st.markdown('**H5 · Annual death-rate change**')
        st.write(_correlation(meta['annual']))
        st.dataframe(tables['h5_annual_groups'], hide_index=True)
        with st.expander('Annual rates and suppressed years'):
            st.dataframe(tables['h5_annual'], hide_index=True)
    if meta['monthly_error']:
        st.error('H5 monthly model: ' + meta['monthly_error'])
    if meta['monthly']:
        st.markdown('**H5 · Monthly death-rate contrasts**')
        st.caption(f"{meta['monthly']['county_months']} county-months · {meta['monthly']['counties']} counties. "
                   'The between-group row tests whether the changes differ. Group-specific rows describe each group.')
        st.dataframe(tables['h5_monthly_contrasts'], hide_index=True)
        with st.expander('Sensitivity to annual count constraints'):
            if meta['sensitivity_error']:
                st.info(meta['sensitivity_error'])
            else:
                st.dataframe(tables['h5_monthly_interval_only'], hide_index=True)
        st.caption('These are exploratory Wald intervals from the count likelihood. Confirm the endpoint filters '
                   'in the original CDC query before assigning the counts an overdose definition.')
        st.download_button('Download H5 p-values and intervals (CSV)', safe_csv(tables['h5_monthly_contrasts']),
                           'h5_monthly_contrasts.csv', 'text/csv')
    st.download_button('Download H1d / H5 source report', bundle(meta, tables),
                       'orcca_h1d_h5_sequencing.zip', 'application/zip')
    _render_evidence(county.county.tolist(), fingerprint)
