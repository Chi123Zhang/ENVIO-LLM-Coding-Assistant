"""Automatic H3 results and evidence answers in the private source workspace."""

from hashlib import sha256

import pandas as pd
import streamlit as st

from .engine import AuditError
from .h3_evidence_memory import fingerprint
from .h3_rank import analyse, download
from .h3_rank_evidence import answer_from_evidence, index, review_gaps

DEFAULT_QUESTION = 'What recorded evidence describes coalition attendance or a barrier to OEND implementation?'


def uploads(epoch):
    st.subheader('3 · Supporting evidence for H3')
    st.caption('Add meeting minutes, sign-in documents or interview transcripts. Dated meeting filenames should identify '
               'the county and date. Add a mapping CSV when a filename lacks its county or when a source needs a meeting date.')
    files = st.file_uploader('H3 supporting documents or ZIP', type=['pdf','docx','txt','zip'],
                             accept_multiple_files=True, key='h3_rank_support_' + epoch) or []
    with st.expander('Map source files to counties and dates'):
        mapping = st.file_uploader('Optional H3 source mapping CSV', type='csv', key='h3_rank_mapping_'+epoch)
        st.download_button('Download H3 mapping template',
                           'source_file,county,document_type,document_date\n',
                           'h3_source_mapping.csv','text/csv',key='h3_rank_template')
        st.caption('Use meeting, interview or supporting_document as the document type. Use YYYY-MM-DD for meeting dates.')
    return [(file.name,file.getvalue()) for file in files], mapping.getvalue() if mapping else b''


def _result(result):
    st.markdown('**Attendance (months 1–3) → OEND strategy starts (months 4–6) → death counts (months 7–9)**')
    st.caption('Each phase is relative to county action-plan approval. County-level Spearman correlations use '
               'two-sided exact permutation tests. These two associations give separate evidence on H3.')
    coverage, draws, envelope = (result[k] for k in ('coverage','draws','envelope'))
    valid = draws.dropna(subset='p_exact')
    if valid.empty:
        st.info('The first link has insufficient county data or no variation in the county rankings.')
    else:
        p = valid.p_exact
        a,b,c = st.columns(3)
        a.metric('Lowest first-link exact p', f'{p.min():.5f}')
        b.metric('Median first-link exact p', f'{p.median():.5f}')
        c.metric('Fits below 0.05', f'{p.lt(.05).sum()} of {len(valid)}')
        completion = 'same-county attendance imputations' if len(draws)>1 else 'observed attendance'
        st.write(f"With {completion}, {int(coverage.first_link.sum())} counties were eligible. "
                 f"Median Spearman ρ was {valid.rho.median():.3f}. "
                 f"{valid.rho.lt(0).sum()} of {len(valid)} estimable fits had a negative association.")
        if len(draws)>1:
            st.caption('The lowest p describes one completed dataset. The distribution summarizes sensitivity to '
                       'missing attendance. Any threshold crossings apply to the corresponding fits.')
    ranks = envelope.dropna(subset='rho')
    if ranks.empty:
        st.info('The second link has insufficient county data or no variation in feasible mortality ranks.')
    else:
        sign = ('Both directions are possible.' if ranks.rho.min()<0<ranks.rho.max() else
                'The feasible rank estimates have a common direction or include a tie.')
        st.write(f'**Strategy starts and later mortality.** {int(coverage.second_link.sum())} counties and '
                 f'{len(envelope):,} feasible rankings. Spearman ρ ranges from {ranks.rho.min():.3f} '
                 f'to {ranks.rho.max():.3f}. {sign}')
        st.caption('Ranking uses recorded death counts and the full allowed integer ranges for suppressed counts. '
                   'The original CDC cause-of-death query must be verified before claiming an opioid-specific endpoint.')
    with st.expander('County coverage and draw results'):
        st.dataframe(coverage,hide_index=True)
        st.dataframe(draws,hide_index=True,column_config={'p_exact':st.column_config.NumberColumn('Exact p',format='%.5f')})
    with st.expander('Separate full indirect-path results from observed attendance'):
        st.caption('These county-month regression estimates use recorded attendance at t−2, documented strategy starts '
                   'at t−1, and county death counts at t. The intervals and p values use county jackknife inference.')
        st.dataframe(result['paths'].rename(columns={'menu':'Strategy','county_months':'County-months','counties':'Counties',
            'ratio':'Indirect ratio','low':'95% lower','high':'95% upper','p_approx':'Approximate p','p_holm':'Holm p',
            'status':'Fit status'}),hide_index=True,column_config={label:st.column_config.NumberColumn(format='%.4f')
                 for label in ('Indirect ratio','95% lower','95% upper','Approximate p','Holm p')})


def _evidence(result, sources, source_mapping, key):
    if not sources:
        st.caption('Add supporting documents above to retrieve dated evidence for the attendance gaps and ask source questions.')
        return None
    auxiliary_key = fingerprint([key,[(n,sha256(raw).hexdigest()) for n,raw in sources],sha256(source_mapping).hexdigest()])
    cached = st.session_state.get('h3_rank_evidence_result')
    cache = st.session_state.setdefault('h3_rank_query_cache',{})
    if not cached or cached[0]!=auxiliary_key:
        with st.spinner('Indexing supporting documents and checking the missing attendance months…'):
            documents, inventory = index(sources,source_mapping,result['coverage'].county.tolist(),
                                         st.session_state.setdefault('h3_rank_parse_cache',{}))
            checks = review_gaps(result['gaps'],documents,cache)
        cached = auxiliary_key,documents,inventory,checks
        st.session_state['h3_rank_evidence_result'] = cached
    _,documents,inventory,checks = cached
    st.markdown('**Answers from the uploaded evidence**')
    count = sum(item['status']=='Indexed' for item in inventory)
    found = sum(bool(item['citations']) for item in checks)
    st.write(f'{count} supporting files indexed. Retrieved a same-county, same-month passage for '
             f'{found} of {len(checks)} missing early attendance records.')
    st.caption('Retrieved passages are evidence for review. The rank model uses the attendance CSVs and the '
               'documented donor procedure. A cited passage does not become an attendance count automatically.')
    with st.expander('Evidence coverage and file inventory'):
        st.dataframe(pd.DataFrame(inventory),hide_index=True)
        st.dataframe(pd.DataFrame([{k:v for k,v in item.items() if k!='citations'} for item in checks]),hide_index=True)
        for check in checks:
            for citation in check['citations']:
                st.markdown(f"**{check['county']} · {check['month']}**")
                _citation(citation)
    question_result = None
    if documents:
        available = sorted({d['county'] for d in documents})
        county = st.selectbox('County for the evidence answer',['All uploaded counties',*available],key='h3_rank_question_county')
        question = st.text_input('Ask about the uploaded H3 evidence',DEFAULT_QUESTION,max_chars=400,key='h3_rank_question')
        scoped = documents if county=='All uploaded counties' else [d for d in documents if d['county']==county]
        if question.strip():
            with st.spinner('Finding passages related to the evidence question…'):
                question_result = answer_from_evidence(question.strip(),scoped,cache)
            if question_result['citations']:
                st.caption('Retrieved passages · '+('BM25, vector search and reranking' if
                           question_result['backend']=='hybrid_rrf' else 'BM25'))
                for doc in question_result['citations']:
                    _citation(doc)
            else:
                st.info('The current evidence scope has no passage matching this question.')
    return dict(inventory=inventory,gap_review=checks,question_result=question_result)


def _citation(doc):
    locator = f"page {doc['page']}, line {doc['line_start']}" if doc.get('locator_kind')=='page' else f"line {doc['line_start']}"
    date = doc.get('meeting_date') or doc.get('document_date') or 'date unverified'
    st.caption(f"{doc['county']} · {date} · {doc['source_file']} · {locator}")
    st.text(doc['text'])


def render(archive,tracker,dictionary,key,sources,source_mapping):
    st.subheader('H3 results and evidence')
    stored = st.session_state.get('h3_rank_result')
    if not stored or stored[0]!=key:
        try:
            with st.spinner('Computing the approval-aligned H3 rank tests from the uploaded records…'):
                stored = key,analyse(archive,tracker,dictionary),None
        except (AuditError,ValueError,KeyError,ArithmeticError) as error:
            stored = key,None,str(error)
        st.session_state['h3_rank_result'] = stored
    _,result,error = stored
    if error:
        st.info('The county-rank analysis is unavailable for these input files. '+error)
        return
    _result(result)
    evidence = None
    try:
        evidence = _evidence(result,sources,source_mapping,key)
    except (AuditError,ValueError,KeyError) as error:
        st.error(str(error))
    st.download_button('Download H3 results and source references',download(result,evidence),
                       'h3_county_rank_report.zip','application/zip',key='h3_rank_download')
