from io import BytesIO
from zipfile import ZipFile

import pandas as pd
from pytest import approx
from streamlit.testing.v1 import AppTest

from orcca_audit.h3_rank import DRAWS, mortality_rank_envelope, rank_phases
from orcca_audit.h3_rank_evidence import index, review_gaps


def test_county_ranks_use_disjoint_phases_and_donor_coverage():
    rows = []
    for rank, county in enumerate(('A','B','C','D','E')):
        for phase in range(1,19):
            rows.append(dict(county=county,approval_month='2021-01',phase_month=phase,starts=rank,
                attendance=None if county=='E' or (county=='D' and phase==2) else 12-rank,
                attendance_month=str(pd.Period('2021-01')+phase-1),y_lo=rank,y_hi=rank,population=100_000))
    coverage, draws, envelope, gaps = rank_phases(pd.DataFrame(rows))
    assert not coverage.set_index('county').loc['E','first_link']
    assert draws.shape==(DRAWS,3) and (draws.rho==-1).all()
    assert draws.p_exact.iloc[0]==approx(2/24)
    assert len(envelope)==1 and envelope.rho.iloc[0]==approx(1)
    assert set(gaps.county)=={'D','E'}


def test_mortality_intervals_can_reverse_the_observed_county_order():
    envelope = mortality_rank_envelope([1,2,3],[0,0,0],[3,3,3],[100,100,100])
    assert len(envelope)==13  # All weak orders of three items, including ties.
    assert envelope.rho.min()==approx(-1)
    assert envelope.rho.max()==approx(1)


def test_auxiliary_uploads_produce_cited_scoped_answers():
    zipped = BytesIO()
    with ZipFile(zipped,'w') as archive:
        archive.writestr('nested/Cayuga_notes.txt','Staffing capacity caused a delay. Total attendance was twelve.')
    mapping = b'source_file,county,document_type,document_date\nCayuga_notes.txt,Cayuga,meeting,2021-03-01\n'
    cache = {}
    documents, inventory = index([('notes.zip',zipped.getvalue())],mapping,['Cayuga'],cache)
    assert inventory[0]['status']=='Indexed'
    _, second = index([('notes.zip',zipped.getvalue())],mapping,['Cayuga'],cache)
    assert second[0]['parse_reused']
    gaps = pd.DataFrame([{'county':'Cayuga','attendance_month':'2021-03'},
                         {'county':'Cayuga','attendance_month':'2021-04'}])
    answers = review_gaps(gaps,documents,{})
    assert answers[0]['citations'][0]['source_file']=='Cayuga_notes.txt'
    assert answers[0]['status']=='Requires source review' and not answers[1]['citations']


def test_h3_page_has_three_downloadable_figures_and_only_the_minimum_p():
    app = AppTest.from_string("""
        import pandas as pd
        from orcca_audit.h3_rank_ui import _evidence_figure, _result

        coverage = pd.DataFrame({'county': ['Alpha'], 'first_link': [True], 'second_link': [True]})
        paths = pd.DataFrame({'menu': ['OEND', 'MOUD'], 'ratio': [1.05, None],
                              'low': [.81, None], 'high': [1.32, None],
                              'p_approx': [.8, None], 'p_holm': [1., None]})
        draws = pd.DataFrame({'rho': [-.65, -.4], 'p_exact': [.05238, .31]})
        envelope = pd.DataFrame({'rho': [-.45, .31]})
        attendance = pd.DataFrame({'county': ['Alpha', 'Alpha'], 'months_after_approval': [1, 2],
                                   'attendance_month': ['2021-01', '2021-02'], 'attendance': [12, None],
                                   'donor_estimate': [False, True]})
        _result(dict(coverage=coverage, paths=paths, draws=draws, envelope=envelope))
        _evidence_figure({'early_attendance': attendance}, [
            {'county': 'Alpha', 'month': '2021-02', 'citations': [{'source_file': 'notes.pdf'}]}])
    """).run()
    assert not app.exception
    assert [(metric.label, metric.value) for metric in app.metric] == [
        ('Lowest first-link exact p', '0.05238')]
    assert len(app.get('image')) == 3
    downloads = app.get('download_button')
    assert len(downloads) == 3
    assert all(button.proto.label == 'Download figure (PNG)' for button in downloads)
