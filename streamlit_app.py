"""Run via: python -m streamlit run streamlit_app.py."""
import streamlit as st
from app import app
from streamlit_frontend import assets
from streamlit_transport import dispatch

st.set_page_config(page_title="SatelliteLens — Satellite Image Classification",
                   page_icon="🛰️", layout="wide", initial_sidebar_state="collapsed")
st.html("""<style>
[data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stDecoration"] {visibility:hidden;height:0;}
[data-testid="stMainBlockContainer"], .block-container {padding:0!important;max-width:none!important;width:100%!important;}
[data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] {gap:0;}
[data-testid="stAppViewContainer"], [data-testid="stMain"] {background:#f7f4eb;}
</style>""")

KEY = "satellitelens_ui"
REPLY = "_satellitelens_reply"
html, css, js = assets()
component = st.components.v2.component("satellitelens_ui", html=html, css=css, js=js, isolate_styles=False)

def handle(request):
    if isinstance(request, dict) and request.get("id") != st.session_state.get(REPLY, {}).get("id"):
        st.session_state[REPLY] = dispatch(app, request)

def on_request():
    state = st.session_state.get(KEY, {})
    if hasattr(state, "get"):
        handle(state.get("request"))

with app.test_client() as client:
    status = client.get("/api/models").get_json()

result = component(key=KEY, data={"status": status, "reply": st.session_state.get(REPLY)},
                   on_request_change=on_request, width="stretch", height="content")
# Fallback for runtimes where the trigger is available on the component result
# rather than its state during the callback.
request = result.request
if isinstance(request, dict) and request.get("id") != st.session_state.get(REPLY, {}).get("id"):
    handle(request)
    st.rerun()
