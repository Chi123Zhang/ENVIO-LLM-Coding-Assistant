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


def test_private_tab_shows_inputs_and_public_tab_hides_uploads(monkeypatch):
    from streamlit.testing.v1 import AppTest

    def page(private):
        from orcca_audit.sequencing_ui import render
        render(private)
    private = AppTest.from_function(page, args=(True,)).run()
    assert private.button(key='sequencing_run').disabled
    assert len(private.get('file_uploader')) == 4
    public = AppTest.from_function(page, args=(False,)).run()
    assert not public.get('file_uploader')


def test_sequencing_own_page_preserves_results_when_h3_is_cleared(monkeypatch):
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    monkeypatch.setenv('ORCCA_DEPLOYMENT_MODE', 'local_private')
    monkeypatch.setenv('ORCCA_ALLOW_PRIVATE_UPLOADS', '1')
    main = Path(__file__).resolve().parents[1] / 'app.py'
    seq_page = 'pages/05_H1d_H5_Sequencing.py'
    at = AppTest.from_file(str(main), default_timeout=60).run().switch_page(seq_page).run()
    assert not at.exception
    assert len(at.get('file_uploader')) == 4

    at.session_state['sequencing_uploads'] = {role: [file] for role, file in fixture_files().items()}
    at.run().button(key='sequencing_run').click().run()
    assert not at.exception
    assert [tab.label for tab in at.tabs] == ['H1d · Deployment', 'H5 · Mortality', 'Meeting evidence']
    before = at.session_state['sequencing_result'][0]

    at.switch_page('pages/04_ORCCA_Workflow.py').run()
    assert all('H1d' not in tab.label for tab in at.tabs)
    assert not any(node.key.startswith('sequencing_') for node in at.get('file_uploader'))
    at.button(key='study_clear').click().run()
    at.switch_page(seq_page).run()
    assert not at.exception
    assert at.session_state['sequencing_result'][0] == before
    assert any('Download H1d / H5 source report' in button.label for button in at.get('download_button'))
