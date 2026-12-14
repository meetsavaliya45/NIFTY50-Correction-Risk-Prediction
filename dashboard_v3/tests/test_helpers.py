"""Logic tests for ui_helpers (no Streamlit/Plotly needed).  Run:  python tests/test_helpers.py"""
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd, joblib
warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import ui_helpers as ui
from live_data import (calculate_live_features, calculate_reference_levels, filter_unfinished_current_session, FEATURES, MARKET_TZ)

def synthetic_raw(n=800, seed=7, end_drawdown=None):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(end="2026-12-11", periods=n)
    close = 18000 * np.exp(np.cumsum(rng.normal(0.0004, 0.008, n)))
    if end_drawdown is not None:                       # force the last day to sit `end_drawdown`% below the 252-day high
        peak = close[-252:].max(); close[-1] = peak * (1 + end_drawdown / 100)
    vix = np.clip(15 + np.cumsum(rng.normal(0, 0.4, n)), 9, 40)
    fx = 82 + np.cumsum(rng.normal(0.01, 0.12, n)); fx[rng.random(n) < 0.04] = np.nan
    return pd.DataFrame({"date": dates, "nifty50_open": close, "nifty50_high": close * 1.004, "nifty50_low": close * 0.996,
                         "nifty50_close": close, "india_vix_close": vix, "usd_inr_close": fx})

def test_bands():
    assert [ui.risk_band(x) for x in (0, 34.99, 35, 59.99, 60, 100)] == ["Low", "Low", "Moderate", "Moderate", "High", "High"]

def test_market_state():
    assert ui.market_state(-10.0)["in_correction"] and ui.market_state(-12)["in_correction"]
    assert not ui.market_state(-9.99)["in_correction"]
    assert ui.market_state(0)["label"] == "At its 252-observation high"
    assert abs(ui.market_state(-5)["progress"] - 0.5) < 1e-9 and ui.market_state(-25)["progress"] == 1.0

def test_reference_peak_definition():
    close = pd.Series([100.0, 98.0, 95.0, 89.0, 91.0])
    levels = calculate_reference_levels(close)
    expected_peak = pd.Series([100.0, 100.0, 100.0, 100.0, 100.0])
    expected_line = expected_peak * 0.90
    assert np.allclose(levels["reference_peak"], expected_peak)
    assert np.allclose(levels["correction_threshold_price"], expected_line)
    assert np.allclose(levels["drawdown"], (close / expected_peak - 1) * 100)
    assert levels["in_correction_now"].astype(int).tolist() == [0, 0, 0, 1, 0]


def test_incomplete_session_filter():
    frame = pd.DataFrame({
        "date": pd.to_datetime(["2026-12-11", "2026-12-14"]),
        "Close": [25800.0, 25900.0],
    })
    during_session = pd.Timestamp("2026-12-14 15:09", tz=MARKET_TZ).to_pydatetime()
    filtered, notes = filter_unfinished_current_session(frame, during_session)
    assert filtered["date"].dt.strftime("%Y-%m-%d").tolist() == ["2026-12-11"]
    assert len(notes) == 1 and "16:15 IST" in notes[0]

    after_buffer = pd.Timestamp("2026-12-14 16:20", tz=MARKET_TZ).to_pydatetime()
    filtered, notes = filter_unfinished_current_session(frame, after_buffer)
    assert filtered["date"].dt.strftime("%Y-%m-%d").tolist() == ["2026-12-11", "2026-12-14"]
    assert notes == []

    weekend = pd.DataFrame({
        "date": pd.to_datetime(["2026-12-14", "2026-12-19"]),
        "Close": [25900.0, 26000.0],
    })
    saturday_evening = pd.Timestamp("2026-12-19 20:00", tz=MARKET_TZ).to_pydatetime()
    filtered, notes = filter_unfinished_current_session(weekend, saturday_evening)
    assert filtered["date"].dt.strftime("%Y-%m-%d").tolist() == ["2026-12-14"]
    assert len(notes) == 1 and "Weekend" in notes[0]


def test_html_one_line():
    for s in (ui.hero_html(), ui.kpi_card("a", "b", "c"), ui.pill("x", ui.LOW),
              ui.risk_panel_html(40, "Moderate", False, 58.5, ui.market_state(-5), "note"), ui.correction_banner_html(ui.market_state(-11))):
        assert "\n" not in s

def test_health_cards():
    full = {"drawdown": -6.8, "nifty_return_5d": .01, "nifty_return_20d": .0855, "nifty_return_60d": .02, "days_since_peak": 120,
            "max_drawdown_20d": -3.1, "vix_level": 19.2, "vix_pct_change": 2.0, "usdinr_return_5d_lag1": .004}
    titles = [c["title"] for c in ui.health_cards(full)]
    assert len(titles) == 7 and "India VIX (fear gauge)" in titles
    hist = ui.health_cards({k: v for k, v in full.items() if k != "vix_level"})
    assert any(c["title"] == "India VIX 1-day change" for c in hist)
    assert ui.health_cards({}) == []                                        # all-missing must not crash
    nan = {k: np.nan for k in full}; assert ui.health_cards(nan) == []

def test_segments_and_reliability():
    d = pd.date_range("2024-01-01", periods=8); f = pd.Series([0, 1, 1, 0, 0, 1, 1, 1])
    assert ui.contiguous_segments(d, f) == [(d[1], d[2]), (d[5], d[7])]
    p = pd.read_csv(ROOT / "data" / "test_set_predictions.csv", parse_dates=["Date"])
    r = ui.band_reliability(p).set_index("Band")
    assert r["Days"].sum() == len(p) == 441 and int(r.loc["High", "Days"]) == 190 and int(r.loc["Low", "Days"]) == 180
    cm = ui.confusion_from_predictions(p); assert cm.tolist() == [[230, 89], [15, 107]]   # matches the old hard-coded matrix

def test_scenarios():
    model = joblib.load(ROOT / "models" / "nifty50_correction_model.joblib")
    raw = synthetic_raw()
    feats = calculate_live_features(raw)
    base = float(model.predict_proba(feats.iloc[[-1]][FEATURES])[:, 1][0]) * 100
    flat, _ = ui.scenario_probability(model, raw, 0.0, float(raw.india_vix_close.iloc[-1]))
    down, f_down = ui.scenario_probability(model, raw, -6.0, 30.0)
    up, _ = ui.scenario_probability(model, raw, +3.0, 12.0)
    assert 0 <= up <= 100 and 0 <= down <= 100
    assert down > flat > up, (down, flat, up)                       # monotonic: a bigger fall must raise the score
    # the scenario row must equal a manual append scored the usual way (no feature drift from trimming to 330 rows)
    c = float(raw.nifty50_close.iloc[-1]) * 0.97
    manual = pd.concat([raw, pd.DataFrame([{"date": raw.date.iloc[-1] + pd.offsets.BDay(1), "nifty50_open": c, "nifty50_high": c, "nifty50_low": c,
             "nifty50_close": c, "india_vix_close": 22.0, "usd_inr_close": np.nan}])], ignore_index=True)
    m = float(model.predict_proba(calculate_live_features(manual).iloc[[-1]][FEATURES])[:, 1][0]) * 100
    s, _ = ui.scenario_probability(model, raw, -3.0, 22.0); assert abs(m - s) < 1e-9, (m, s)
    print(f"  base={base:.1f}%  flat={flat:.1f}%  -6%/VIX30={down:.1f}%  +3%/VIX12={up:.1f}%  trimmed==full-history: OK")

if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("PASS", name)
