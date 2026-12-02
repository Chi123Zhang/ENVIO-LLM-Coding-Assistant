import streamlit as st

from orcca_audit.policy import private_uploads_allowed
from orcca_audit.research_access import render_access
from orcca_audit.sequencing_ui import render
from orcca_audit.workspace_navigation import H1D, select_workspace

st.set_page_config(page_title='ORCCA H1d', layout='wide')
render_access()
select_workspace(H1D)
render(private_uploads_allowed(), hypothesis='h1d')
