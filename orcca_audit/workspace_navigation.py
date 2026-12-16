"""Workspace choices available from each research page."""

import streamlit as st

from .workflow import invalidate

H3 = 'H3 study preparation'
LEGACY = 'Legacy data audit'
H1D = 'H1d strategy deployment'
H5 = 'H5 mortality outcomes'
H2B = 'H2b non-opioid overdose'
MAIN = 'pages/04_ORCCA_Workflow.py'
PAGES = {H1D: 'pages/05_ORCCA_H1d.py', H5: 'pages/06_ORCCA_H5.py', H2B: 'pages/07_ORCCA_H2b.py'}
OPTIONS = (H3, LEGACY, H1D, H5, H2B)


def render_sidebar():
    for path, label in (
        ('app.py', 'Document Coding'),
        (MAIN, 'ORCCA Workflow'),
        (PAGES[H1D], 'ORCCA H1d'),
        (PAGES[H5], 'ORCCA H5'),
        (PAGES[H2B], 'ORCCA H2b'),
    ):
        st.sidebar.page_link(path, label=label)


def select_workspace(active=None):
    current = active or st.session_state.get('workflow_workspace', H3)
    if current not in OPTIONS:
        current = H3
    choice = st.radio('Workspace', OPTIONS, index=OPTIONS.index(current), key='workflow_workspace_widget')
    if choice == current:
        return choice
    if choice in PAGES:
        st.switch_page(PAGES[choice])
    if choice != st.session_state.get('workflow_workspace', H3):
        st.session_state['workflow_workspace'] = choice
        st.session_state.pop('workflow_input_files', None)
        st.session_state['workflow_upload_epoch'] = st.session_state.get('workflow_upload_epoch', 0) + 1
        invalidate(st.session_state, 'Workspace changed. Load inputs for this study; earlier findings are not current.')
    if active in PAGES:
        st.switch_page(MAIN)
    return choice
