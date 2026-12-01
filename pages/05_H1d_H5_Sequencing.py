import streamlit as st

from orcca_audit.policy import private_uploads_allowed
from orcca_audit.research_access import render_access
from orcca_audit.sequencing_ui import render

st.set_page_config(page_title='H1d and H5 Sequencing', layout='wide')
render_access()
st.sidebar.page_link('pages/04_ORCCA_Workflow.py', label='Open H3 study workflow')
render(private_uploads_allowed())
