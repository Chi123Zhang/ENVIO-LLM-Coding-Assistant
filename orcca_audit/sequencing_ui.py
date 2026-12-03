"""Private source reconstruction for OEND sequencing."""

from hashlib import sha256
import json

import pandas as pd
import streamlit as st

from .engine import AuditError
from .exports import safe_csv
from .h3_evidence_memory import MAX_BYTES, MAX_FILES, fingerprint as evidence_fingerprint
from .sequencing import analyse, bundle
from . import sequencing_charts as charts
from .sequencing_evidence import DEFAULT_QUERY, METHODS, case_query, date_cases, record_timing, search_meetings
from .sequencing_findings import meeting_conclusion
from .sequencing_report import h1d_report
from .sequencing_stats import BASELINE, EXPLICIT, LATE_WINDOW, MAX_ASSIGNMENTS, statistics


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
        st.session_state.pop('sequencing_evidence_timings', None)
    if role in {'tracker', 'dictionary'}:
        st.session_state.pop('sequencing_h1d_result', None)
    if role != 'meetings':
        st.session_state.pop('sequencing_h5_result', None)
        st.session_state.pop('sequencing_h5_robustness', None)


def _remember_upload(role, key, multiple):
    _forget_upload(role)
    uploaded = st.session_state.get(key)
    files = uploaded if multiple else [uploaded] if uploaded is not None else []
    if multiple and (len(files) > MAX_FILES or sum(f.size for f in files) > MAX_BYTES):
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
    for key in ('sequencing_h1d_result', 'sequencing_h5_result', 'sequencing_h5_robustness', 'sequencing_uploads',
                'sequencing_evidence', 'sequencing_evidence_memory', 'sequencing_parse_memory',
                'sequencing_evidence_timings'):
        st.session_state.pop(key, None)
    st.session_state['sequencing_epoch'] = st.session_state.get('sequencing_epoch', 0) + 1


def _meeting_upload():
    with st.expander('Supporting documents for AI evidence', expanded=True):
        st.caption('Upload meeting PDFs to generate source-backed conclusions and measure search and memory timing. '
                   'Tracker and REDCap files are sufficient for the county statistics and the first two figures.')
        files = _upload('meetings', 'H1d meeting PDFs', ['pdf'], multiple=True)
        st.caption(f'Up to {MAX_FILES} PDFs and {MAX_BYTES // (1024 * 1024)} MB total. '
                   'Include the county and meeting date in each filename.')
        uploaded = st.session_state.get(f"sequencing_meetings_{st.session_state.get('sequencing_epoch', 0)}", [])
        if len(uploaded) > MAX_FILES or sum(file.size for file in uploaded) > MAX_BYTES:
            st.error('The meeting upload exceeds the file or size limit.')
    return files


def _render_evidence(counties, audit, run_key, files, comparison):
    cases = date_cases(audit)
    flagged = sum(case['flagged_reports'] for case in cases.values())
    with st.expander('AI tools · Verify strategy dates in meeting records', expanded=True):
        st.write(f'{len(cases)} strategies to review across {flagged} Tracker reports. '
                 'Compare the 09b fast-track flag with reported implementation and approval months.')
        st.caption('Run the search to get a conclusion about documented delivery and the reported start month. '
                   'Each finding points to an original meeting passage for review.')
        if not files:
            st.caption('Add meeting PDFs under Supporting documents for AI evidence at the top of this page.')

        target = st.selectbox('Evidence review case', ['County-wide search', *cases], key='h1d_evidence_case')
        case = cases.get(target)
        if case:
            county = case['county']
            st.text(case['strategy'] or target)
            if case['setting']:
                st.text(case['setting'])
            if case['description']:
                st.text(case['description'])
            st.caption(f"Reported start {', '.join(case['reported_start_months'])} · "
                       f"Approval {', '.join(case['reported_approval_months'])} · "
                       f"Tracker rows {', '.join(map(str, case['tracker_rows']))}")
        else:
            county = st.selectbox('Evidence county', counties, key='sequencing_county')
        month = st.text_input('Meeting month (optional, YYYY-MM)', key='sequencing_evidence_month').strip()
        query_key = 'h1d_evidence_query_' + evidence_fingerprint([run_key, target, county])[:12]
        query = st.text_area('Evidence query', value=case_query(case) if case else DEFAULT_QUERY,
                             key=query_key, max_chars=1500).strip()
        compare = 'Compare both methods'
        mode = st.radio('Retrieval method', [compare, *METHODS.values()], horizontal=True, key='h1d_evidence_method')
        backends = tuple(method for method, label in METHODS.items() if mode in (compare, label))
        key = evidence_fingerprint([run_key, target, county, month, query, backends,
                                    sorted((name, sha256(raw).hexdigest()) for name, raw in files)])
        timings = st.session_state.setdefault('sequencing_evidence_timings', {})
        previous = st.session_state.get('sequencing_evidence')
        result = previous[1] if previous and previous[0] == key else None
        if st.button('Find meeting evidence', key='h1d_find_evidence', disabled=not files or not query):
            st.session_state.pop('sequencing_evidence', None)
            result = None
            try:
                with st.spinner('Indexing meetings and finding source passages…'):
                    result = search_meetings(files, counties, county, month, query, backends,
                        st.session_state.setdefault('sequencing_parse_memory', {}),
                        st.session_state.setdefault('sequencing_evidence_memory', {}))
                    result.update(review_case=case, tracker_sources=[dict(role=role, file=name, sha256=digest)
                                                                    for role, name, digest in run_key])
                    result['conclusion'] = meeting_conclusion(result, case)
                st.session_state['sequencing_evidence'] = key, result
                record_timing(timings, key, result)
            except AuditError as error:
                st.error(str(error))
        if result:
            _render_meeting_conclusion(result['conclusion'], h1d_report(result, comparison))
        _render_runtime(timings.get(key, []))
        if result:
            _render_evidence_results(result)


def _render_meeting_conclusion(conclusion, report):
    st.subheader('H1d conclusion from meeting evidence')
    st.write(conclusion['observation'])
    st.markdown('**Tracker start-date review**')
    if months := conclusion.get('tracker_start_months'):
        st.text(f"Tracker start month(s): {', '.join(months)}")
    st.write(conclusion['timing'])
    st.download_button('Download readable H1d report (PDF)', report, 'h1d_evidence_report.pdf', 'application/pdf',
                       key='h1d_readable_evidence_report')
    if conclusion['evidence']:
        with st.expander('Source quotes used in this conclusion', expanded=True):
            for item in conclusion['evidence']:
                methods = ', '.join(METHODS[method] for method in item['retrieval_methods'])
                date = f" · {item['meeting_date']}" if item['meeting_date'] else ''
                st.text(f"{item['kind']} · {item['source_file']}{date} · page {item['page']}, "
                        f"excerpt starts at line {item['line_start']} · {methods}")
                st.text(item['quote'])
    st.caption('The conclusion uses the retrieved quotations. H1d estimates use the uploaded Tracker records.')


def _render_evidence_results(result):
    st.caption(f"{result['in_scope_files']} in-scope PDFs · {result['scoped_chunks']} source passages · "
               f"{result['reused_parses']}/{result['indexed_files']} PDF parses reused · "
               f"{result['indexing_seconds']:.2f} s for corpus preparation")
    if not result['in_scope_files']:
        st.info('No text-bearing PDFs in this county and meeting month. Check the upload and date filter.')
    searches = result['results']
    method_order = list(searches)
    if searches.get('hybrid_rrf', {}).get('citations'):
        method_order.remove('hybrid_rrf')
        method_order.insert(0, 'hybrid_rrf')
    for tab, method in zip(st.tabs([METHODS[method] for method in method_order]), method_order):
        with tab:
            search = searches[method]
            if search['status'] == 'hybrid_unavailable_no_fallback':
                st.warning('Hybrid retrieval could not run. The BM25 tab, when selected for this run, shows its own result.')
            citations = search['citations']
            memory = 'Results reused from this session' if search.get('memory_reused') else 'New search'
            st.caption(f"{len(citations)} results · {search['elapsed_seconds']:.3f} s · {memory}")
            for rank, passage in enumerate(citations, 1):
                st.text(f"{rank}. {passage['source_file']} · page {passage['page']} · line {passage['line_start']}")
                st.text(passage['text'])
    inventory = pd.DataFrame(result['inventory'])
    if inventory.status.eq('Excluded').any():
        st.dataframe(inventory[inventory.status.eq('Excluded')], hide_index=True)
    st.download_button('Download H1d evidence and search log (JSON)', json.dumps(result, ensure_ascii=False, indent=2),
                       'h1d_meeting_evidence.json', 'application/json')


def _figure(png, name, alt):
    st.image(png, width='stretch', alt=alt)
    st.download_button('Download figure (PNG)', png, name + '.png', 'image/png', key=name)


def _render_runtime(rows):
    st.markdown('**Figure 3 · AI retrieval and source memory**')
    if not rows:
        st.caption('Run a meeting search to plot its timing. Run the same search again to compare a repeat using source memory.')
        return
    data = pd.DataFrame(rows)
    _figure(charts.runtime(data), 'h1d_ai_memory_runtime', 'Elapsed times for PDF preparation and retrieval.')
    table = data.rename(columns={'run': 'Run', 'step': 'Step', 'seconds': 'Seconds', 'reused': 'Memory reused', 'status': 'Status'})
    st.dataframe(table, hide_index=True, column_config={'Seconds': st.column_config.NumberColumn(format='%.4f')})
    st.download_button('Download timing table (CSV)', safe_csv(table), 'h1d_ai_memory_timing.csv', 'text/csv')
    st.caption('Times cover PDF preparation and search, including any model and index loading. '
               'The repeat is measured with the same query, scope, methods, and source versions in this session.')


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
    meetings = _meeting_upload() if deployment else []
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
    if deployment and 'h1d_statistical_comparison' not in tables:
        extra, assignments = statistics(tables['h1d_counties'], tables['h1d_slot_source_audit'])
        tables.update(extra)
        meta['h1d_unresolved_start_assignments'] = assignments
    st.download_button(f'Download {label} source report', bundle(meta, tables),
                       f'orcca_{hypothesis}_sequencing.zip', 'application/zip')
    if deployment:
        _render_h1d(meta, tables)
        _render_comparison(meta, tables)
        _render_evidence(tables['h1d_counties'].county.tolist(), tables['h1d_slot_source_audit'], fingerprint, meetings,
                         tables['h1d_statistical_comparison'])
    else:
        _render_h5(meta, tables, fingerprint)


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


def _comparison_table(frame):
    columns = {'measure': 'Measure', 'counties': 'Counties', 'median_higher_early': 'Median · ≥50% early',
               'median_lower_early': 'Median · <50% early', 'rho': 'Spearman ρ',
               'p_permutation': 'Exact p', 'p_approx': 'Approximate p', 'p_holm_exact': 'Holm p'}
    selected = [column for column in columns if column in frame]
    st.dataframe(frame[selected].rename(columns=columns), hide_index=True,
                 column_config={name: st.column_config.NumberColumn(format='%.4f')
                                for name in ('Spearman ρ', 'Exact p', 'Approximate p', 'Holm p')})


def _render_comparison(meta, tables):
    county = tables['h1d_counties']
    comparison = tables['h1d_statistical_comparison']
    sensitivity = tables['h1d_county_sensitivity']
    late = comparison.loc[comparison.endpoint.eq(LATE_WINDOW)].iloc[0]
    st.subheader('H1d statistical comparison')
    if pd.notna(late.p_permutation):
        st.write(f"**Documented starts in approval months +4 to +6** · Spearman ρ {late.rho:.3f} · "
                 f"Exact p {late.p_permutation:.4f} · Holm p {late.p_holm_exact:.4f}")
    st.markdown('**Figure 1 · Early rollout and later expansion**')
    _figure(charts.rollout(county), 'h1d_rollout_and_starts',
            'County scatterplots of opening share, time to peak, and strategy starts in approval months four to six.')
    _comparison_table(comparison)
    st.caption('The opening share and both fixed-window counts form the three exploratory measures in the Holm correction. '
               'Exact two-sided tests assume exchangeability and are available for three to eight counties with varying ranks. '
               'Fixed-window counts use strategy slots with consistent identity and a recorded start month.')

    st.markdown('**Figure 2 · County and reporting-rule sensitivity**')
    difference = (county[EXPLICIT] - county[BASELINE]).abs()
    default_county = int(difference.fillna(-1).to_numpy().argmax())
    choice = st.selectbox('County shown in sensitivity figure', county.county, index=default_county, key='h1d_sensitivity_county')
    trajectory = tables['h1d_monthly_trajectories'].loc[lambda rows: rows.county.eq(choice)]
    _figure(charts.sensitivity(sensitivity, trajectory, choice), 'h1d_county_and_reporting_sensitivity',
            'Rank correlations with each county omitted and the selected county trajectory under two rules.')
    st.caption('Shaded months have unknown explicit status. Both trajectories use the same baseline peak threshold.')
    with st.expander('Sensitivity statistics and fixed-window checks'):
        st.dataframe(sensitivity.rename(columns={'omitted_county': 'County omitted', 'measure': 'Measure',
                    'counties': 'Counties', 'rho': 'Spearman ρ', 'p_permutation': 'Exact p', 'p_approx': 'Approximate p'})
                    [['County omitted', 'Measure', 'Counties', 'Spearman ρ', 'Exact p', 'Approximate p']], hide_index=True,
                    column_config={column: st.column_config.NumberColumn(format='%.4f')
                                   for column in ('Spearman ρ', 'Exact p', 'Approximate p')})
        _comparison_table(tables['h1d_fixed_window_checks'])
        assignments = meta['h1d_unresolved_start_assignments']
        bounds = tables['h1d_unresolved_start_sensitivity']
        if assignments > MAX_ASSIGNMENTS:
            st.caption(f'{assignments:,} possible counts from unresolved slots exceed the enumeration limit of {MAX_ASSIGNMENTS}.')
        elif assignments > 1 and not bounds.empty:
            st.caption(f'{len(bounds)} scenarios assign unresolved slots in or out of months +4 to +6. '
                       'Exact p-values in this check are unadjusted.')
            st.dataframe(bounds.drop(columns='p_approx'), hide_index=True)


def _render_h5(meta, tables, fingerprint):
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
        st.page_link('pages/05_ORCCA_H1d.py', label='Review the Tracker early-start evidence in H1d')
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
        _render_h5_robustness(tables, fingerprint)


def _render_h5_robustness(tables, fingerprint):
    from io import BytesIO
    from zipfile import ZIP_DEFLATED, ZipFile

    from .h5_robustness import robustness
    from .ratio_chart import forest

    st.subheader('H5 · Approval window and county sensitivity')
    st.caption('Compare the full-period model with six complete months on each side of approval. The full-period refit '
               'and six-month fit both omit the approval month and use monthly count intervals.')
    stored = st.session_state.get('sequencing_h5_robustness')
    if stored and stored[0] != fingerprint:
        st.session_state.pop('sequencing_h5_robustness', None)
        stored = None
    if st.button('Compare H5 windows and county influence', key='h5_robustness_run'):
        st.session_state.pop('sequencing_h5_robustness', None)
        stored = None
        try:
            with st.spinner('Fitting the balanced window and omitting each county in turn…'):
                result = robustness(tables['h5_monthly_input_bounds'], tables['h5_monthly_contrasts'])
            stored = fingerprint, result
            st.session_state['sequencing_h5_robustness'] = stored
        except (AuditError, ValueError, ArithmeticError) as error:
            st.error(str(error))
    if stored:
        scenarios, influence = stored[1]
        image = forest(scenarios, label='scenario', xlabel='Between-group ratio of post/pre death rates')
        if image:
            st.image(image, width='stretch', alt='H5 between-group rate ratios across the approval and uncertainty checks.')
        view = {'scenario': 'Comparison', 'counties': 'Counties', 'county_months': 'County-months',
                'estimate': 'Rate ratio', 'low': '95% lower', 'high': '95% upper', 'p_approx': 'Approximate p',
                'status': 'Fit status'}
        numeric = {label: st.column_config.NumberColumn(format='%.4f')
                   for label in ('Rate ratio', '95% lower', '95% upper', 'Approximate p')}
        st.dataframe(scenarios.rename(columns=view), hide_index=True, column_config=numeric)
        st.caption('The delete-county jackknife uses variation across county omissions with an approximate t reference. '
                   'The other intervals are model based. Approval anchors these timing checks.')
        with st.expander('County omission fits'):
            st.dataframe(influence.rename(columns={**view, 'scenario': 'County omitted'}), hide_index=True,
                         column_config=numeric)
        output = BytesIO()
        with ZipFile(output, 'w', ZIP_DEFLATED) as archive:
            archive.writestr('approval_windows.csv', safe_csv(scenarios))
            archive.writestr('county_omissions.csv', safe_csv(influence))
            archive.writestr('README.txt', 'H5 exploratory rate-ratio checks. The baseline uses annual constraints. '
                'The two comparison windows exclude approval month and use monthly suppression intervals. '
                'All county omissions use the baseline model and contribute to the approximate t jackknife.\n')
        st.download_button('Download H5 sensitivity results', output.getvalue(), 'h5_window_sensitivity.zip', 'application/zip')
