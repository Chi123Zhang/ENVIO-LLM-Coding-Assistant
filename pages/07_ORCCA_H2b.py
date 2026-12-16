import streamlit as st

from orcca_audit.h2b_ui import render
from orcca_audit.policy import private_uploads_allowed
from orcca_audit.research_access import render_access
from orcca_audit.workspace_navigation import H2B, render_sidebar, select_workspace

st.set_page_config(page_title='ORCCA H2b', layout='wide')
render_sidebar()
render_access()
select_workspace(H2B)
render(private_uploads_allowed())
