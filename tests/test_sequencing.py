from io import BytesIO
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest
from openpyxl import load_workbook
from scipy.stats import nbinom

from orcca_audit.h3_sources import demo_sources
from orcca_audit.sequencing import analyse, bundle, correlation
from orcca_audit.sequencing_h5 import _likelihood


def test_exact_rank_test_keeps_ties():
    result = correlation([4, 3, 2, 1], [4, 2, 2, 1])
    assert result['rho'] == pytest.approx(0.9486833)
    assert result['p_permutation'] == pytest.approx(4 / 24)


def test_joint_annual_likelihood_sums_feasible_monthly_allocations():
    panel = pd.DataFrame(dict(county=['A', 'A'], year=['2020', '2020'], lo=[1, 1], hi=[9, 9],
                              annual_lo=[4, 4], annual_hi=[4, 4], population=[100000, 100000]))
    design = np.ones((2, 1))
    theta = np.log([3, .25])
    objective, constrained = _likelihood(panel, design, annual_constraints=True)
    dist = nbinom(4, 4/7)
    assert constrained == 1
    assert np.exp(-objective(theta)) == pytest.approx(sum(dist.pmf(y)*dist.pmf(4-y) for y in [1, 2, 3]))
    panel.annual_lo = panel.annual_hi = 19
    with pytest.raises(ValueError, match='bounds conflict'):
        _likelihood(panel, design, annual_constraints=True)


def fixture_files():
    sources, _ = demo_sources()
    tracker = load_workbook(BytesIO(sources['tracker'][1]))
    ws = tracker['orcca_tracker_v2']
    ws.cell(1, 10, 'hcs_orc209b_1')
    ws.cell(1, 11, 'hcs_orc209j_1_yr')
    ws.cell(1, 12, 'hcs_orc209j_1_mo')
    for i, row in enumerate(list(ws.values)[1:], 2):
        month = row[1].split('_')[0]
        event = {'january': 'november_2020', 'february': 'december_2020',
                 'march': 'january_2021', 'april': 'february_2021'}[month]
        ws.cell(i, 2, event+'_arm_1')
        ws.cell(i, 8, 2020)
        ws.cell(i, 9, 11)
        ws.cell(i, 10, int(row[0] == 1))
        ws.cell(i, 11, 2020)
        ws.cell(i, 12, 8)
    dictionary = load_workbook(BytesIO(sources['dictionary'][1]))
    dd = dictionary['ORCCAT_DD']
    dd.append(['DEMO','hcs_orc209b_1','Did the community fast-track the strategy?', '', '1, Yes | 0, No'])
    for field in ['hcs_orc2b', 'hcs_orc2b1', 'hcs_orc2b2', 'hcs_orc2b3']:
        dd.append(['DEMO',field,"Changes to last month's ORCCAT entries?", '',
                   '0, No, there are no changes to report since last month | 1, Yes'])
    output = {}
    for name, book in [('tracker', tracker), ('dictionary', dictionary)]:
        buf = BytesIO()
        book.save(buf)
        output[name] = name+'.xlsx', buf.getvalue()
    return output


def test_h1d_coverage_distinguishes_missing_month_from_baseline_carry():
    files = fixture_files()
    info, tables = analyse(files)
    assert info['monthly'] is None and info['h1d']['counties'] == 2
    assert len(tables['h1d_counties']) == 2
    audit = tables['h1d_slot_source_audit']
    assert audit.date_comparison_agrees.eq(False).any()
    missing = tables['h1d_monthly_trajectories'].query("county == 'Demo 2' and month == '2021-01'").iloc[0]
    assert missing.baseline_active == 1 and pd.isna(missing.explicit_rule_active)
    with ZipFile(BytesIO(bundle(info, tables))) as z:
        assert z.testzip() is None and 'h1d_slot_source_audit.csv' in z.namelist()


@pytest.mark.parametrize('page,run_key,count', [
    ('pages/05_ORCCA_H1d.py', 'h1d_run', 3),
    ('pages/06_ORCCA_H5.py', 'h5_run', 4),
])
def test_public_pages_run_uploaded_files_in_the_current_session(monkeypatch, page, run_key, count):
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    main = Path(__file__).resolve().parents[1] / 'app.py'
    monkeypatch.setenv('ORCCA_DEPLOYMENT_MODE', 'public_demo')
    at = AppTest.from_file(str(main), default_timeout=60).run().switch_page(page).run()
    assert not at.exception
    assert at.button(key=run_key).disabled
    assert len(at.get('file_uploader')) == count
    if run_key == 'h1d_run':
        assert any(element.label == 'H1d meeting PDFs' for element in at.get('file_uploader'))
    files = fixture_files()
    for role, (name, data) in files.items():
        at.file_uploader(key=f'sequencing_{role}_0').set_value(
            (name, data, 'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet'))
    at.run()
    if run_key == 'h5_run':
        annual = pd.DataFrame([{'County': f'Demo {i} County, NY', 'County Code': f'99{i:03d}',
                                'Year Code': year, 'Deaths': 20 + i + year - 2020, 'Population': 50000}
                               for i in (1, 2) for year in (2020, 2021, 2022)])
        assert at.button(key=run_key).disabled
        at.file_uploader(key='sequencing_annual_0').set_value(
            ('annual.csv', annual.to_csv(index=False).encode(), 'text/csv')).run()
    assert not at.button(key=run_key).disabled
    at.button(key=run_key).click().run()
    assert not at.exception and not at.error
    assert any(button.label.startswith('Download H') and button.label.endswith('source report')
               for button in at.get('download_button'))

    other_session = AppTest.from_file(str(main), default_timeout=60).run().switch_page(page).run()
    assert other_session.button(key=run_key).disabled
    assert 'sequencing_uploads' not in other_session.session_state
    assert not other_session.get('download_button')


def test_workspace_options_and_independent_results(monkeypatch):
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    from orcca_audit.workspace_navigation import H1D, H3, H5, MAIN, OPTIONS, PAGES

    monkeypatch.setenv('ORCCA_DEPLOYMENT_MODE', 'local_private')
    monkeypatch.setenv('ORCCA_ALLOW_PRIVATE_UPLOADS', '1')
    main = Path(__file__).resolve().parents[1] / 'app.py'
    at = AppTest.from_file(str(main), default_timeout=60).run().switch_page(MAIN).run()
    selector = at.radio(key='workflow_workspace_widget')
    assert selector.value == H3
    assert selector.options == list(OPTIONS)
    assert all('H1d' not in tab.label for tab in at.tabs)
    selector.set_value(H1D).run()
    assert any(heading.value == 'H1d Strategy Deployment' for heading in at.title)

    files = {role: [file] for role, file in fixture_files().items()}
    at.session_state['sequencing_uploads'] = files
    at.switch_page(PAGES[H1D]).run().button(key='h1d_run').click().run()
    assert not at.exception
    before = at.session_state['sequencing_h1d_result'][0]
    at.radio(key='workflow_workspace_widget').set_value(H5).run()
    assert any(heading.value == 'H5 Mortality Outcomes' for heading in at.title)
    assert at.button(key='h5_run').disabled
    assert sum(caption.value.startswith('Retained:') for caption in at.caption) == 2

    annual = pd.DataFrame([{'County': f'Demo {i} County, NY', 'County Code': f'99{i:03d}',
                            'Year Code': year, 'Deaths': 20 + i + year - 2020, 'Population': 50000}
                           for i in (1, 2) for year in (2020, 2021, 2022)])
    at.session_state['sequencing_uploads'] = {
        **files, 'annual': [('annual.csv', annual.to_csv(index=False).encode())],
    }
    at.switch_page(PAGES[H5]).run().button(key='h5_run').click().run()
    assert not at.exception
    assert at.session_state['sequencing_h5_result'][1][0]['annual']['counties'] == 2
    assert at.session_state['sequencing_h1d_result'][0] == before

    at.switch_page(MAIN).run().button(key='study_clear').click().run()
    at.switch_page(PAGES[H1D]).run()
    assert not at.exception
    assert at.session_state['sequencing_h1d_result'][0] == before
    assert any(button.label == 'Download H1d source report' for button in at.get('download_button'))
    assert sum(button.label == 'Download figure (PNG)' for button in at.get('download_button')) == 2
    assert any('Figure 3 · AI retrieval and source memory' in element.value for element in at.markdown)
    assert at.radio(key='h1d_evidence_method').value == 'Compare both methods'
    assert at.button(key='h1d_find_evidence').disabled


def test_h1d_evidence_keeps_shared_scope_and_reuses_only_unchanged_parses(monkeypatch):
    from orcca_audit import sequencing_evidence as evidence

    files = [('Cayuga_2021-05-01.pdf', b'old'), ('Lewis_2021-05-01.pdf', b'other')]
    counties = ['Cayuga', 'Lewis']
    parsed, searches = [], []

    def parse(name, raw, counties):
        parsed.append((name, raw))
        county = name.split('_')[0]
        return [dict(county=county, month='2021-05', chunk_id=raw.decode(), source_file=name)]

    def search(query, docs, cache, *, backend):
        searches.append((backend, [doc['chunk_id'] for doc in docs]))
        key = backend, query, tuple(doc['chunk_id'] for doc in docs)
        reused = key in cache
        cache[key] = True
        return dict(citations=docs, memory_reused=reused)

    monkeypatch.setattr(evidence, 'parse_pdf', parse)
    monkeypatch.setattr(evidence, 'cached_search', search)
    parse_memory, search_memory = {}, {}

    def run(files):
        return evidence.search_meetings(files, counties, 'Cayuga', '2021-05', 'naloxone',
                                        evidence.METHODS, parse_memory, search_memory)

    first, repeat = run(files), run(files)
    changed = run([(files[0][0], b'updated'), files[1]])
    assert first['in_scope_files'] == 1
    assert first['reused_parses'] == 0 and repeat['reused_parses'] == 2 and changed['reused_parses'] == 1
    assert all(search['memory_reused'] for search in repeat['results'].values())
    assert not any(search['memory_reused'] for search in changed['results'].values())
    assert parsed == [*files, (files[0][0], b'updated')]
    assert searches == [(method, [doc]) for doc in ('old', 'old', 'updated') for method in evidence.METHODS]


def test_h1d_conclusion_uses_explicit_activity_dates_and_original_quotes():
    from orcca_audit.sequencing_findings import meeting_conclusion

    case = dict(setting='North Coalition', reported_start_months=['2020-05'])
    report = 'The North Coalition provided pop-up naloxone training at the fair.'
    passage = dict(text=report, source_file='County_2021-09-23.pdf', meeting_date='2021-09-23',
                   page=4, line_start=7)
    plans = dict(passage, text='We plan to start naloxone distribution in May 2020. '
                 'The North Coalition did not provide naloxone training. '
                 'The goal calls for providing naloxone training by July 2021. '
                 'A clinician has been trained to provide naloxone training.')

    def conclude(items):
        return meeting_conclusion(dict(in_scope_files=1, results={
            'bm25': {'citations': items}, 'hybrid_rrf': {'citations': items}}), case)

    later = conclude([plans, passage])
    assert 'pop-up training' in later['observation'] and 'north coalition' in later['observation']
    assert 'unresolved' in later['timing'] and later['candidate_start_months'] == []
    assert [(row['quote'], row['page'], row['retrieval_methods']) for row in later['evidence']] == [
        (report, 4, ['bm25', 'hybrid_rrf'])]

    exact = conclude([dict(passage, text='The North Coalition began naloxone distribution in May 2020.')])
    assert exact['candidate_start_months'] == ['2020-05'] and 'consistent' in exact['timing']

    different = conclude([dict(passage, text='The North Coalition began naloxone distribution in June 2020.')])
    assert '2020-06' in different['timing'] and 'consistent' not in different['timing']
    missing = conclude([plans])
    assert 'no explicit statement' in missing['observation'] and not missing['evidence']


def test_h1d_page_writes_a_conclusion_after_the_meeting_search(monkeypatch):
    from streamlit.testing.v1 import AppTest
    from orcca_audit import sequencing_ui as ui

    def search(files, counties, county, month, query, backends, parse_memory, search_memory):
        evidence = dict(text='Our coalition provided online naloxone training.', source_file='source.pdf',
                        meeting_date='2021-09-23', page=3, line_start=9)
        return dict(county=county, meeting_month=month, query=query,
                    in_scope_files=1, scoped_chunks=1, reused_parses=0, indexed_files=1, indexing_seconds=.1,
                    inventory=[dict(status='In scope')], results={backend: dict(
                        citations=[evidence], status='retrieved', elapsed_seconds=.1) for backend in backends})

    monkeypatch.setattr(ui, 'search_meetings', search)
    app = AppTest.from_string("""
        import pandas as pd
        from orcca_audit import sequencing_ui as ui
        comparison = pd.DataFrame([dict(measure='Documented starts', counties=8, rho=-.945,
                                        p_permutation=.0018, p_holm_exact=.0054)])
        ui._render_evidence(['A'], pd.DataFrame({'date_comparison_agrees': [], 'county': [], 'slot': []}),
                            (('tracker','tracker.xlsx','digest'),), [('source.pdf', b'pdf')], comparison)
    """).run()
    assert not app.subheader
    app.button(key='h1d_find_evidence').click().run()
    assert not app.exception
    assert app.subheader[0].value == 'H1d conclusion from meeting evidence'
    assert any('online training' in element.value for element in app.markdown)
    assert any('source.pdf' in element.value and 'page 3' in element.value for element in app.text)
    assert app.session_state.sequencing_evidence[1]['conclusion']['evidence'][0]['page'] == 3
    assert any(button.label == 'Download readable H1d report (PDF)' for button in app.get('download_button'))
    assert [tab.label for tab in app.tabs] == ['BM25 + vector search + reranking', 'BM25']


def test_h1d_readable_report_uses_current_evidence_and_escapes_uploaded_text():
    from pypdf import PdfReader

    from orcca_audit.sequencing_report import h1d_report

    result = dict(county='County A', meeting_month='2021-09', query='Verify <training>',
                  review_case=dict(slot=3), in_scope_files=1, scoped_chunks=5,
                  results={'hybrid_rrf': {'citations': [{}]}},
                  conclusion=dict(observation='OEND <training> took place.', timing='Start month unresolved.',
                                  tracker_start_months=['2020-09'], evidence=[dict(
                                      retrieval_methods=['hybrid_rrf'], meeting_date='2021-09-23',
                                      kind='Delivery reported', source_file='minutes <draft>.pdf', page=14,
                                      line_start=27, quote='The program provided <training>.')]))
    comparison = pd.DataFrame([dict(measure='Documented starts', counties=8, rho=-.945,
                                    p_permutation=.0018, p_holm_exact=.0054)])
    report = h1d_report(result, comparison)
    reader = PdfReader(BytesIO(report))
    text = ' '.join(' '.join(page.extract_text().split()) for page in reader.pages)
    assert 'County A | Strategy 3 | 2021-09' in text
    assert '0.0054' in text and 'Start month unresolved.' in text
    assert 'page 14' in text and 'minutes <draft>.pdf' in text
    assert 'The program provided <training>.' in text


def test_h1d_comparisons_recompute_for_changed_measurements():
    from orcca_audit.sequencing_stats import BASELINE, EXPLICIT, OPENING, EARLY_WINDOW, LATE_WINDOW, statistics

    names = list('ABCD')
    county = pd.DataFrame({'county': names, 'pct_early': [10, 35, 65, 90],
        'more_early': [False, False, True, True], 'strategies': [3, 3, 4, 4],
        'approval_month': ['2021-02'] * 4, 'slots_with_unresolved_identity_or_date': [0, 0, 0, 1],
        OPENING: [30, 20, 65, 80], BASELINE: [3, 4, 5, 7], EXPLICIT: [3, 4, None, 8],
        EARLY_WINDOW: [2, 0, 1, 4], LATE_WINDOW: [0, 1, 2, 4]})
    audit = pd.DataFrame({'county': names, 'slot': [1] * 4, 'strategy_code': [1] * 4,
                          'implementation_month': ['2021-05', '2021-07', '2021-06', '2021-06']})
    first, assignments = statistics(county, audit)
    different, _ = statistics(county.assign(**{LATE_WINDOW: [4, 1, 0, 0]}), audit)
    before = first['h1d_statistical_comparison'].set_index('endpoint').loc[LATE_WINDOW]
    after = different['h1d_statistical_comparison'].set_index('endpoint').loc[LATE_WINDOW]
    assert before.rho == pytest.approx(1) and after.rho < 0
    assert before.p_permutation == pytest.approx(2 / 24)
    assert before.p_holm_exact == pytest.approx(.25)
    assert before.median_higher_early == 3 and after.median_higher_early == 0
    assert len(first['h1d_county_sensitivity']) == 15
    assert assignments == len(first['h1d_unresolved_start_sensitivity']) == 2


def test_h1d_timing_does_not_pair_measurements_across_inputs():
    from orcca_audit.sequencing_charts import runtime
    from orcca_audit.sequencing_evidence import record_timing

    initial = dict(indexing_seconds=7, reused_parses=0, indexed_files=2,
                   results={'bm25': dict(elapsed_seconds=1, citations=['evidence'])})
    repeat = dict(initial, indexing_seconds=.1, reused_parses=2,
                  results={'bm25': dict(elapsed_seconds=.002, citations=['evidence'], memory_reused=True)})
    history = {}
    record_timing(history, 'original', initial)
    assert runtime(pd.DataFrame(history['original'])).startswith(b'\x89PNG')
    record_timing(history, 'original', repeat)
    record_timing(history, 'new inputs', initial)
    assert [row['seconds'] for row in history['original']] == [7, 1, .1, .002]
    assert [row['seconds'] for row in history['new inputs']] == [7, 1]
    assert history['original'][2]['reused'] == '2/2 PDFs'


def test_h5_balanced_window_and_county_jackknife(monkeypatch):
    from orcca_audit import h5_robustness as h5

    months = pd.period_range('2020-01', '2021-06', freq='M').astype(str)
    panel = pd.DataFrame([dict(month=month, county=county, approval_month=approval, more_early=early)
                          for county, approval, early in [('A', '2020-07', True), ('B', '2020-08', True),
                              ('C', '2020-07', False), ('D', '2020-08', False)] for month in months])
    calls = []

    def fit(data, *, annual_constraints):
        calls.append((len(data), annual_constraints))
        ratio = sum(ord(c) - 60 for c in data.county.unique()) / 25
        return pd.DataFrame([dict(contrast=h5.H5_CONTRAST, rate_ratio=ratio, lower_95=.5, upper_95=1.5,
                                  p_value=.5)]), {}

    monkeypatch.setattr(h5, 'fit_monthly', fit)
    baseline, _ = fit(panel, annual_constraints=True)
    calls.clear()
    scenarios, influence = h5.robustness(panel, baseline)
    assert calls == [(54, True)] * 4 + [(48, False), (68, False)]
    assert influence.scenario.tolist() == list('ABCD')
    cluster = scenarios.iloc[1]
    assert cluster.low < cluster.estimate < cluster.high
    assert scenarios.iloc[3].county_months == 48
    aligned = h5.approval_window(panel)
    assert aligned.groupby('county').months_from_approval.apply(set).map(
        lambda values: values == (set(range(-6, 7)) - {0})).all()
