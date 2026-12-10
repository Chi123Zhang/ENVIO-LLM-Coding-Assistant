"""Independent H2b analysis page."""

from hashlib import sha256

import pandas as pd
import streamlit as st

from .engine import AuditError
from .exports import safe_csv
from .h2b import ENDPOINT, EXPOSURE, OUTCOME_COLUMNS, analyse, demo_inputs

DEMO = 'Synthetic example'
RESEARCH = 'Private research files'


def render(private):
    st.title('H2b Non-Opioid Overdose Mortality')
    st.write('Is greater deployment of evidence-based strategies associated with fewer fatal drug overdoses '
             'in which no opioid involvement was recorded?')
    st.caption('The exposure counts active OEND, MOUD and safer prescribing strategies in the previous calendar month. '
               'All three Tracker categories require known counts. This measures deployment, while service volume remains unknown.')
    with st.expander('Outcome definition and model'):
        st.write('Supply resident drug overdose deaths with underlying cause X40–X44, X60–X64, X85 or Y10–Y14, '
                 'excluding deaths with any opioid involvement code T40.0–T40.4 or T40.6. Deaths with unspecified drugs '
                 'can be present when no opioid code was recorded.')
        st.markdown('[CDC cause-of-death definitions](https://www.cdc.gov/nchs/hus/sources-definitions/cause-of-death.htm)')
        st.write('The interval Poisson model adjusts for county and a linear calendar trend, with a population offset. '
                 'The approximate 95% interval and two-sided p-value use delete-one-county jackknife inference. '
                 'The exercise estimates an exploratory association.')

    mode = st.radio('Data source', (DEMO, RESEARCH), horizontal=True, key='h2b_mode') if private else DEMO
    files, query = (), 'Synthetic data generated with a known inverse association'
    if mode == RESEARCH:
        left, right = st.columns(2)
        with left:
            tracker = st.file_uploader('Original Tracker workbook', ['xlsx'], key='h2b_tracker')
        with right:
            dictionary = st.file_uploader('REDCap dictionary', ['xlsx'], key='h2b_dictionary')
        outcome = st.file_uploader('H2b county-month mortality CSV', ['csv'], key='h2b_outcome')
        st.caption('Give exact counts the same lower and upper value. For suppression, supply the source’s allowed '
                   'bounds. Leave unknown counts blank. Include the county population for that month or year.')
        st.download_button('Download mortality CSV template', safe_csv(pd.DataFrame(columns=OUTCOME_COLUMNS)),
                           'h2b_mortality_template.csv', 'text/csv', on_click='ignore')
        query = st.text_input('Mortality query reference', placeholder='Saved query name or source and filter reference',
                              key='h2b_query', max_chars=250).strip()
        confirmed = st.checkbox('I verified the outcome uses the overdose definition and excludes all opioid involvement codes.',
                                key='h2b_confirmed')
        if all(item is not None for item in (tracker, dictionary, outcome)):
            files = tuple((item.name, item.getvalue()) for item in (tracker, dictionary, outcome))
        signature = (mode, query, *((name, sha256(data).hexdigest()) for name, data in files))
        ready = bool(files and query and confirmed)
        label = 'Run H2b from original sources'
    else:
        st.info('The example uses generated Tracker workbooks and mortality counts to test the full workflow.')
        signature, ready, label = (DEMO,), True, 'Run synthetic H2b example'

    if st.button(label, type='primary', disabled=not ready, key='h2b_run'):
        st.session_state.pop('h2b_result', None)
        with st.spinner('Matching county-months and fitting the H2b model…'):
            try:
                summary, coverage = analyse(*(files or demo_inputs()))
            except (AuditError, ValueError) as error:
                st.error(str(error))
            else:
                st.session_state['h2b_result'] = (signature, summary, coverage)

    saved = st.session_state.get('h2b_result')
    if not ready or not saved or saved[0] != signature:
        return
    _, summary, coverage = saved
    st.subheader('H2b results')
    classification = 'Synthetic demonstration' if mode == DEMO else 'Exploratory private research'
    st.caption(classification)
    rr, low, high, p = (summary[key] for key in ('rate_ratio', 'ci_low', 'ci_high', 'p_approx'))
    samples, rate, interval, significance = st.columns(4)
    samples.metric('Matched county-months', summary['county_months'], f"{summary['counties']} counties",
                   delta_color='off')
    rate.metric('Rate ratio', f'{rr:.3f}' if rr is not None else 'Unavailable')
    interval.metric('Approx. 95% interval', f'{low:.3f}–{high:.3f}' if low is not None else 'Unavailable')
    significance.metric('Approx. p-value', f'{p:.4g}' if p is not None else 'Unavailable')
    if p is not None:
        direction = 'lower' if rr < 1 else 'higher' if rr > 1 else 'the same'
        conclusion = ('The interval includes 1.' if low <= 1 <= high else 'The interval excludes 1.')
        st.write(f'For each additional active strategy in the previous month, the estimated rate was {direction}. '
                 f'{conclusion}')
    else:
        st.info(summary['status'])
    st.caption(f"{summary['suppressed_county_months']} matched counts retained as suppression intervals.")
    with st.expander('County coverage'):
        st.dataframe(coverage, hide_index=True)
        st.download_button('Download county coverage (CSV)', safe_csv(coverage), 'h2b_county_coverage.csv',
                           'text/csv', on_click='ignore')
    exported = dict(classification=classification, endpoint=ENDPOINT, exposure=EXPOSURE, query_reference=query, **summary)
    st.download_button('Download H2b results (CSV)', safe_csv([exported]), 'h2b_results.csv', 'text/csv', on_click='ignore')
