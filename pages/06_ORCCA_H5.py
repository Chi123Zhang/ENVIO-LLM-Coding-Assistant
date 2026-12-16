import streamlit as st

from orcca_audit.research_access import render_access
from orcca_audit.sequencing_ui import render
from orcca_audit.workspace_navigation import H5, render_sidebar, select_workspace

st.set_page_config(page_title='ORCCA H5', layout='wide')
render_sidebar()
render_access(sequencing=True)
select_workspace(H5)
render(hypothesis='h5')
