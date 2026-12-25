"""Reuse the existing UI; modify only HTTP transport and static asset addresses."""
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent

def assets():
    template = (ROOT / "templates/index.html").read_text()
    html = template.split("<body>", 1)[1].split("</body>", 1)[0]
    css = (ROOT / "static/css/app.css").read_text()
    js = (ROOT / "static/js/app.js").read_text()
    js = js.replace("(function(){\nconst root=document.getElementById('satellite-lens');if(!root)return;",
                    "function initSatellite(root,bridge){", 1)
    js = js.replace("const r=await fetch('/api/models',{cache:'no-store'});if(!r.ok)throw Error('Unable to check model files.');\n  const s=await r.json();modelAvailability=s.models;",
                    "const s=bridge.status;if(!s?.models)throw Error('Unable to check model files.');modelAvailability=s.models;")
    js = re.sub(r"async function postForm\(path, form\)\{.*?\n\}", "async function postForm(path, form){return bridge.request(path,form);}", js, count=1, flags=re.S)
    js = js.replace("/static/samples/", "app/static/samples/").replace("/static/evaluation/", "app/static/evaluation/")
    js = js.replace("icons();refreshStatus();\n})();", "bridge.onStatus(refreshStatus);icons();refreshStatus();\n}")
    assert "function initSatellite" in js and "fetch(" not in js and "bridge.onStatus" in js
    bridge = (ROOT / "static/js/streamlit_bridge.js").read_text()
    return html, css, bridge + "\n" + js
