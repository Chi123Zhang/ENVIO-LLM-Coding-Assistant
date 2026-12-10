from pathlib import Path

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from orcca_audit.engine import AuditError
from orcca_audit.h2b import LOWER, OUTCOME_COLUMNS, UPPER, analyse, demo_inputs, load_outcome, strategy_exposure
from orcca_audit.workspace_navigation import H2B, MAIN, PAGES

ROOT = Path(__file__).resolve().parents[1]


def csv_source(rows):
    return 'mortality.csv', pd.DataFrame(rows, columns=OUTCOME_COLUMNS).to_csv(index=False).encode()


def test_endpoint_distinguishes_zeros_intervals_and_unknowns():
    result = load_outcome(csv_source([
        ('Demo 1', '2024-12', 0, 0, 100_000),
        ('Demo 1', '2025-01', 1, 9, 100_000),
        ('Demo 1', '2025-02', '', '', 100_000),
    ]))
    assert result.loc[0, [LOWER, UPPER]].tolist() == [0, 0]
    assert result.loc[1, [LOWER, UPPER]].tolist() == [1, 9]
    assert result.loc[2, [LOWER, UPPER]].isna().all()
    with pytest.raises(AuditError, match='missing required columns'):
        load_outcome(('generic.csv', b'county,month,Deaths,population\nDemo 1,2024-12,7,100000'))
    with pytest.raises(AuditError, match='both bounds'):
        load_outcome(csv_source([('Demo 1', '2024-12', 0, '', 100_000)]))
    with pytest.raises(AuditError, match='one row per county-month'):
        load_outcome(csv_source([('Cayuga', '2024-12', 0, 0, 100_000),
                                 ('Cayuga County, NY', '2024-12', 1, 9, 100_000)]))


def test_full_example_recovers_known_direction_and_matches_exact_calendar_lag():
    tracker, dictionary, mortality = demo_inputs()
    result, coverage = analyse(tracker, dictionary, mortality)
    assert result['county_months'] == coverage.included.sum() == 72
    assert result['counties'] == 6
    assert result['suppressed_county_months'] == 18
    assert result['rate_ratio'] == pytest.approx(0.836, abs=.001)
    assert result['ci_low'] < result['rate_ratio'] < result['ci_high'] < 1
    assert 0 < result['p_approx'] < .05
    exposure = strategy_exposure(tracker, dictionary)
    january = exposure[exposure.month.eq('2025-01')]
    assert set(january.tracker_month) == {'2024-12'}
    with pytest.raises(AuditError, match='do not overlap'):
        analyse(tracker, dictionary, csv_source([('Demo 1', '2024-01', 5, 5, 100_000)]))


def test_workspace_navigation_and_synthetic_export(monkeypatch):
    monkeypatch.delenv('ORCCA_DEPLOYMENT_MODE', raising=False)
    at = AppTest.from_file(str(ROOT / 'app.py'), default_timeout=60).run().switch_page(MAIN).run()
    at.radio(key='workflow_workspace_widget').set_value(H2B).run()
    assert not at.exception
    assert at.title[0].value == 'H2b Non-Opioid Overdose Mortality'
    at.switch_page(PAGES[H2B]).run()
    assert len(at.get('file_uploader')) == 0
    at.button(key='h2b_run').click().run()
    assert not at.exception and not at.error
    assert at.metric[1].value == '0.836'
    assert 'Download H2b results (CSV)' in [button.proto.label for button in at.get('download_button')]


def test_private_mode_requires_provenance_and_invalidates_changed_input(monkeypatch):
    from io import BytesIO

    monkeypatch.setenv('ORCCA_DEPLOYMENT_MODE', 'local_private')
    monkeypatch.setenv('ORCCA_ALLOW_PRIVATE_UPLOADS', '1')
    uploads = {}
    for role, (name, contents) in zip(('tracker', 'dictionary', 'outcome'), demo_inputs()):
        upload = BytesIO(contents)
        upload.name = name
        uploads[f'h2b_{role}'] = upload
    monkeypatch.setattr(st, 'file_uploader', lambda *args, key, **kwargs: uploads.get(key))
    at = AppTest.from_file(str(ROOT / 'app.py'), default_timeout=60).run().switch_page(PAGES[H2B]).run()
    at.radio(key='h2b_mode').set_value('Private research files').run()
    assert at.button(key='h2b_run').disabled
    at.text_input(key='h2b_query').set_value('Verified example source')
    at.checkbox(key='h2b_confirmed').check().run()
    at.button(key='h2b_run').click().run()
    assert not at.exception and not at.error and at.metric
    at.text_input(key='h2b_query').set_value('Different source').run()
    assert not at.metric
