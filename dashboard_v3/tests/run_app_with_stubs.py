"""
Executes app.py end-to-end with lightweight stand-ins for streamlit and plotly, on simulated market data.
Catches Python/logic errors (NameError, KeyError, pandas errors, broken HTML, swallowed section failures).
It does NOT prove the visual rendering or that Streamlit/Plotly accept every argument: do a real `streamlit run app.py` too.
Run:  python tests/run_app_with_stubs.py
"""
import sys, types, runpy, warnings
from pathlib import Path
from contextlib import contextmanager
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "tests"))
from test_helpers import synthetic_raw

class Ctx:
    def __enter__(self): return self
    def __exit__(self, *a): return False
    def __getattr__(self, n): return lambda *a, **k: None
class SS(dict):
    __getattr__ = dict.get
def make_streamlit(log):
    st = types.ModuleType("streamlit"); st.session_state = SS()
    def deco(*a, **k):
        def wrap(f):
            def inner(*x, **y): return f(*x, **y)
            inner.clear = lambda: None; return inner
        return wrap(a[0]) if (len(a) == 1 and callable(a[0])) else wrap
    st.cache_data = deco; st.cache_resource = deco
    st.set_page_config = lambda **k: None
    def markdown(body, unsafe_allow_html=False, **k):
        log["md"].append((body, unsafe_allow_html))
    st.markdown = markdown
    st.tabs = lambda labels: [Ctx() for _ in labels]
    st.columns = lambda spec, **k: [Ctx() for _ in range(spec if isinstance(spec, int) else len(spec))]
    st.expander = lambda *a, **k: Ctx(); st.spinner = lambda *a, **k: Ctx(); st.container = lambda **k: Ctx()
    st.button = lambda *a, **k: log["click"]
    st.radio = lambda label, options, index=0, **k: options[index]
    st.slider = lambda label, lo, hi, value, step=None, **k: value
    st.warning = lambda m, **k: log["warn"].append(m); st.error = lambda m, **k: log["err"].append(m)
    st.info = lambda *a, **k: log["info"].append(a); st.caption = lambda *a, **k: None; st.write = lambda *a, **k: None
    st.plotly_chart = lambda fig, **k: log.__setitem__("charts", log["charts"] + 1)
    st.dataframe = lambda *a, **k: log.__setitem__("tables", log["tables"] + 1)
    st.metric = lambda *a, **k: None
    def stop(): raise SystemExit("st.stop()")
    st.stop = stop
    return st
class Dummy:
    def __init__(self, *a, **k): pass
    def __getattr__(self, n): return lambda *a, **k: None
def make_plotly():
    go = types.ModuleType("plotly.graph_objects")
    for n in ("Figure", "Indicator", "Scatter", "Bar", "Pie", "Heatmap"): setattr(go, n, Dummy)
    pl = types.ModuleType("plotly"); pl.graph_objects = go
    return pl, go

def run(name, fetch_mode):
    log = {"md": [], "warn": [], "err": [], "info": [], "charts": 0, "tables": 0, "click": False}
    st = make_streamlit(log); pl, go = make_plotly()
    for m in ("streamlit", "plotly", "plotly.graph_objects", "live_data", "ui_helpers", "app"): sys.modules.pop(m, None)
    sys.modules.update({"streamlit": st, "plotly": pl, "plotly.graph_objects": go})
    import live_data
    def fetch():
        if fetch_mode == "fail": raise RuntimeError("Yahoo Finance did not return usable NIFTY 50 OHLC data.")
        raw = synthetic_raw(end_drawdown=-12.0 if fetch_mode == "correction" else None)
        feats = live_data.calculate_live_features(raw)
        return raw, feats, feats.iloc[[-1]][live_data.FEATURES].copy(), []
    live_data.fetch_latest_market_data = fetch
    import joblib; sys.modules["joblib"] = joblib
    runpy.run_path(str(ROOT / "app.py"), run_name="__main__")
    # checks
    bad_html = []
    for body, unsafe in log["md"]:
        if unsafe and "<style>" not in body:
            if "\n" in body or body.startswith("    "): bad_html.append(body[:80])
    swallowed = [w for w in log["warn"] if "temporarily unavailable" in str(w)]
    res = st.session_state.get("live_result"); err = st.session_state.get("live_error")
    print(f"[{name}] charts={log['charts']} tables={log['tables']} html_blocks={sum(1 for b,u in log['md'] if u)} "
          f"live_ok={res is not None} live_error={'yes' if err else 'no'} swallowed_section_errors={len(swallowed)} multi-line-html={len(bad_html)}")
    assert not swallowed, swallowed
    assert not bad_html, bad_html
    joined = " ".join(b for b, u in log["md"])
    return log, res, err, joined

if __name__ == "__main__":
    log, res, err, txt = run("live ok", "ok")
    assert res and 0 <= res["probability"] <= 100 and "Showing stored data" not in txt
    assert "already in a correction" not in txt
    print(f"   probability={res['probability']:.1f}% band={res['band']}")
    log, res, err, txt = run("live fetch fails", "fail")
    assert res is None and err and "Showing stored data, not today" in txt and any("Live estimate unavailable" in e for e in log["err"])
    log, res, err, txt = run("NIFTY already in correction", "correction")
    assert res and "already in a correction" in txt
    print("ALL APP SCENARIOS PASSED")
