"""
Presentation helpers for the NIFTY 50 Correction Radar dashboard.

Pure Python (pandas / numpy only): no Streamlit or Plotly imports, so everything here can be unit-tested.
Nothing in this file changes the model, the features or the live-data retrieval; the what-if helper simply calls the
existing `live_data.calculate_live_features` and the saved model.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from live_data import FEATURES, calculate_live_features

# --------------------------------------------------------------------------------------------- palette
BG, CARD, LINE = "#07070B", "#10101A", "#242434"
TEXT, MUTED = "#F4F4F8", "#9494AA"
PINK, PINK_SOFT = "#FF3D9A", "#FF78BC"
LOW, MOD, HIGH, NEUTRAL = "#34D399", "#FBBF24", "#FF4D6D", "#9494AA"

# Display bands are unchanged from the original app (Low <35, Moderate 35-<60, High >=60).
BAND_LOW_MAX, BAND_HIGH_MIN = 35.0, 60.0
BAND_COLORS = {"Low": LOW, "Moderate": MOD, "High": HIGH}
BAND_HEADLINE = {
    "Low": "Few warning signs right now",
    "Moderate": "Warning signs are building",
    "High": "Many warning signs are present",
}
BAND_MEANING = {
    "Low": "Most of the model's warning signals are quiet. This is a reading of conditions, not a promise that no fall will happen.",
    "Moderate": "Some warning signals are active. Worth keeping an eye on, but not a reason to act on its own.",
    "High": "Many of the model's warning signals are active. It means conditions resemble past periods that were followed by a 10%+ fall, not that a fall is certain.",
}

FRIENDLY = {
    "nifty_return_5d": "NIFTY 5-session return",
    "nifty_return_20d": "NIFTY 20-session return",
    "nifty_return_60d": "NIFTY 60-session return",
    "drawdown": "Distance below 252-observation reference peak",
    "days_since_peak": "Observations since 252-observation peak",
    "max_drawdown_20d": "Worst dip in last 20 observations",
    "vix_close_change_1d": "India VIX 1-day change",
    "vix_close_pct_change_1d": "India VIX 1-day % change",
    "usdinr_return_5d_lag1": "USD/INR 5-session move (lagged)",
}


def risk_band(pct: float) -> str:
    """Identical to the original app's banding."""
    if pct < BAND_LOW_MAX:
        return "Low"
    if pct < BAND_HIGH_MIN:
        return "Moderate"
    return "High"


def html(s: str) -> str:
    """Collapse an HTML snippet to one line so Markdown never treats indented lines as code blocks."""
    return " ".join(line.strip() for line in s.strip().splitlines() if line.strip())


def hex_rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"


# --------------------------------------------------------------------------------------------- market state
def market_state(drawdown_pct: float) -> dict:
    """Describe current drawdown from the rolling 252-observation reference peak."""
    dd = float(drawdown_pct)
    progress = float(min(1.0, max(0.0, abs(dd) / 10.0))) if dd < 0 else 0.0
    gap = max(0.0, 10.0 - abs(dd)) if dd < 0 else 10.0
    if dd <= -10:
        return {"label": "Already in correction", "color": HIGH, "progress": 1.0, "in_correction": True,
                "text": f"NIFTY is {abs(dd):.1f}% below its 252-observation reference peak, at or beyond the 10% correction threshold."}
    if dd <= -7:
        return {"label": "Close to the correction line", "color": HIGH, "progress": progress, "in_correction": False,
                "text": f"NIFTY is {abs(dd):.1f}% below its 252-observation reference peak, {gap:.1f} percentage points from the 10% threshold."}
    if dd <= -3:
        return {"label": "Pullback from highs", "color": MOD, "progress": progress, "in_correction": False,
                "text": f"NIFTY is {abs(dd):.1f}% below its 252-observation reference peak ({gap:.1f} percentage points from the 10% threshold)."}
    if dd < -0.05:
        return {"label": "Near its highs", "color": LOW, "progress": progress, "in_correction": False,
                "text": f"NIFTY is {abs(dd):.1f}% below its 252-observation reference peak."}
    return {"label": "At its 252-observation high", "color": LOW, "progress": 0.0, "in_correction": False,
            "text": "NIFTY is trading at its rolling 252-observation reference peak."}


# --------------------------------------------------------------------------------------------- health indicators
def _fmt_pct(x, digits=2, sign=True):
    if x is None or pd.isna(x):
        return "n/a"
    return f"{x:+.{digits}f}%" if sign else f"{x:.{digits}f}%"


def health_cards(vals: dict) -> list[dict]:
    """
    vals keys (any may be missing/NaN): drawdown (%), nifty_return_5d/20d/60d (fractions), days_since_peak,
    max_drawdown_20d (%), vix_level, vix_change, vix_pct_change (%), usdinr_return_5d_lag1 (fraction).
    Status labels are simple rules of thumb for readability; they are NOT model outputs.
    """
    g = lambda k: vals.get(k, np.nan)
    cards = []

    dd = g("drawdown")
    if pd.notna(dd):
        s = market_state(dd)
        cards.append({"title": "Distance below 252-observation peak", "value": _fmt_pct(dd, 2, sign=False), "status": s["label"],
                      "color": s["color"], "note": "How far NIFTY is below the highest close in the current and previous 251 available observations."})

    for k, label, weak, soft in (("nifty_return_20d", "20-session momentum", -0.05, 0.0),
                                 ("nifty_return_60d", "60-session momentum", -0.08, 0.0)):
        r = g(k)
        if pd.notna(r):
            status, color = (("Positive", LOW) if r >= soft else (("Soft", MOD) if r > weak else ("Weak", HIGH)))
            cards.append({"title": label, "value": _fmt_pct(r * 100), "status": status, "color": color,
                          "note": "NIFTY's return over the period. Falling momentum often comes before deeper pullbacks."})

    m = g("max_drawdown_20d")
    if pd.notna(m):
        status, color = (("Calm", LOW) if m > -2 else (("Choppy", MOD) if m > -5 else ("Sharp dip", HIGH)))
        cards.append({"title": "Worst dip, last 20 observations", "value": _fmt_pct(m, 2, sign=False), "status": status,
                      "color": color, "note": "The largest peak-to-trough fall inside the last 20 available observations."})

    lvl, vp = g("vix_level"), g("vix_pct_change")
    if pd.notna(lvl):
        status, color = (("Calm", LOW) if lvl < 18 else (("Elevated", MOD) if lvl < 25 else ("High", HIGH)))
        sub = f" ({_fmt_pct(vp, 1)} today)" if pd.notna(vp) else ""
        cards.append({"title": "India VIX (fear gauge)", "value": f"{lvl:.2f}", "status": status, "color": color,
                      "note": f"Expected near-term volatility{sub}. Higher means more fear in the options market."})
    elif pd.notna(vp):
        status, color = (("Spiking", HIGH) if vp >= 10 else (("Rising", MOD) if vp >= 3 else (("Easing", LOW) if vp <= -3 else ("Steady", NEUTRAL))))
        cards.append({"title": "India VIX 1-day change", "value": _fmt_pct(vp, 1), "status": status, "color": color,
                      "note": "Daily change in India VIX. Sudden jumps signal rising fear."})

    fx = g("usdinr_return_5d_lag1")
    if pd.notna(fx):
        status, color = (("Rupee weakening", HIGH) if fx >= 0.015 else (("Rupee softening", MOD) if fx >= 0.005 else
                         (("Rupee firming", LOW) if fx <= -0.005 else ("Stable", NEUTRAL))))
        cards.append({"title": "USD/INR 5-session move", "value": _fmt_pct(fx * 100), "status": status, "color": color,
                      "note": "Lagged one session, as used by the model. Rising USD/INR means a weaker rupee."})

    d = g("days_since_peak")
    if pd.notna(d):
        d = int(d)
        status, color = (("Fresh high", LOW) if d <= 10 else (("Recent high", LOW) if d <= 60 else
                         (("Aging high", MOD) if d <= 150 else ("Long since high", MOD))))
        cards.append({"title": "Observations since 252-observation high", "value": f"{d}", "status": status, "color": color,
                      "note": "Available market observations since NIFTY last closed at its rolling 252-observation high."})
    return cards


# --------------------------------------------------------------------------------------------- html components
def pill(text: str, color: str) -> str:
    return html(f'<span class="pill" style="color:{color};background:{hex_rgba(color, .14)};border-color:{hex_rgba(color, .45)}">{text}</span>')


def kpi_card(label: str, value: str, sub: str = "", sub_color: str = MUTED) -> str:
    return html(f'<div class="kpi"><div class="kpi-label">{label}</div><div class="kpi-value">{value}</div>'
                f'<div class="kpi-sub" style="color:{sub_color}">{sub}</div></div>')


def status_card(c: dict) -> str:
    return html(f'<div class="kpi"><div class="kpi-label">{c["title"]}</div><div class="kpi-value">{c["value"]}</div>'
                f'<div style="margin:6px 0 8px 0">{pill(c["status"], c["color"])}</div>'
                f'<div class="kpi-note">{c["note"]}</div></div>')


def hero_html() -> str:
    return html("""
    <div class="hero">
      <div class="hero-badge">NIFTY 50 &middot; EARLY-WARNING DASHBOARD</div>
      <h1>NIFTY 50 <span>Correction Radar</span></h1>
      <p class="hero-sub">How likely is NIFTY 50 to fall <b>10% or more below its recent rolling 252-observation reference peak</b> within the next
      <b>20 available market observations</b>? See the latest completed-session risk estimate, what is driving it, and how it behaved in the past.</p>
      <div class="hero-points"><span>1 &nbsp;Latest session risk level</span><span>2 &nbsp;What is driving it</span><span>3 &nbsp;How it behaved before</span></div>
    </div>""")


def risk_panel_html(score: float, band: str, signal_on: bool, threshold: float, state: dict, hit_note: str = "") -> str:
    color = BAND_COLORS[band]
    sig_color = HIGH if signal_on else LOW
    sig_text = "Correction-risk signal" if signal_on else "No correction-risk signal"
    bar = (f'<div class="bar"><div style="width:{state["progress"] * 100:.0f}%;background:linear-gradient(90deg,{PINK_SOFT},{state["color"]})"></div></div>')
    return html(f"""
    <div class="panel">
      <div class="kpi-label">Risk level</div>
      <div class="risk-title" style="color:{color}">{band.upper()} RISK</div>
      <div class="risk-head">{BAND_HEADLINE[band]}</div>
      <p class="risk-text">{BAND_MEANING[band]}</p>
      {('<p class="risk-hit">' + hit_note + '</p>') if hit_note else ''}
      <div class="row-sep"></div>
      <div class="kpi-label">Model classification</div>
      <div style="margin:4px 0 10px 0">{pill(sig_text, sig_color)} <span class="kpi-note">&nbsp;signal line at {threshold:.1f}%</span></div>
      <div class="kpi-label">Where NIFTY stands</div>
      <div style="margin:4px 0 8px 0">{pill(state['label'], state['color'])}</div>
      {bar}
      <div class="bar-scale"><span>at high</span><span>10% correction line</span></div>
      <p class="kpi-note" style="margin-top:6px">{state['text']}</p>
    </div>""")


def correction_banner_html(state: dict) -> str:
    return html(f"""<div class="banner" style="border-color:{hex_rgba(HIGH, .55)};background:{hex_rgba(HIGH, .10)}">
    <b style="color:{HIGH}">NIFTY is already in a correction.</b> {state['text']}
    The model was built to anticipate the <i>start</i> of a correction, so the probability above is less meaningful in this state.</div>""")


def step_card(num: str, title: str, text: str) -> str:
    return html(f'<div class="step"><div class="step-num">{num}</div><div class="step-title">{title}</div><div class="kpi-note">{text}</div></div>')


# --------------------------------------------------------------------------------------------- data helpers
def contiguous_segments(dates: pd.Series, flags: pd.Series) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Return (start, end) date pairs for consecutive rows where flags == 1."""
    out, start, prev = [], None, None
    for d, f in zip(pd.to_datetime(dates), flags):
        if f == 1 and start is None:
            start = d
        if f != 1 and start is not None:
            out.append((start, prev)); start = None
        prev = d
    if start is not None:
        out.append((start, prev))
    return out


def band_reliability(pred: pd.DataFrame) -> pd.DataFrame:
    """Share of held-out test days in each display band that were actually followed by a correction."""
    p = pred.copy()
    p["Band"] = pd.cut(p["Correction_probability_pct"], [-0.001, BAND_LOW_MAX, BAND_HIGH_MIN, 100.001],
                       labels=["Low", "Moderate", "High"], right=False)
    g = p.groupby("Band", observed=False)["Actual_correction_within_20d"].agg(["count", "sum", "mean"])
    g = g.reindex(["Low", "Moderate", "High"])
    g.columns = ["Days", "Followed by correction", "Share"]
    return g.reset_index()


def confusion_from_predictions(pred: pd.DataFrame) -> np.ndarray:
    a, b = pred["Actual_correction_within_20d"].astype(int), pred["Predicted_correction"].astype(int)
    return np.array([[int(((a == 0) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())],
                     [int(((a == 1) & (b == 0)).sum()), int(((a == 1) & (b == 1)).sum())]])


def explain_table(contrib: pd.DataFrame) -> pd.DataFrame:
    c = contrib.copy()
    c["Label"] = c["Feature"].map(FRIENDLY).fillna(c["Feature"])
    return c


# --------------------------------------------------------------------------------------------- what-if
def scenario_probability(model, live_raw: pd.DataFrame, nifty_pct: float, vix_level: float):
    """
    Append ONE hypothetical next session to the real recent history, recompute the nine features with the app's own
    `calculate_live_features`, and score them with the saved model. Illustrative only: not a forecast.
    (The USD/INR feature is lagged by one session, so a hypothetical FX move cannot change the score and is not offered.)
    Returns (probability_pct, feature_row Series).
    """
    base = live_raw.tail(330).copy().reset_index(drop=True)  # >=252 rows: last-row features are identical to using the full history
    last = base.iloc[-1]
    close = float(last["nifty50_close"]) * (1 + nifty_pct / 100.0)
    nxt = {"date": pd.Timestamp(last["date"]) + pd.offsets.BDay(1), "nifty50_open": close, "nifty50_high": close,
           "nifty50_low": close, "nifty50_close": close, "india_vix_close": float(vix_level), "usd_inr_close": np.nan}
    cols = list(base.columns)
    new = pd.concat([base, pd.DataFrame([{c: nxt.get(c, np.nan) for c in cols}])], ignore_index=True)
    feats = calculate_live_features(new)
    row = feats.iloc[[-1]][FEATURES]
    return float(model.predict_proba(row)[:, 1][0]) * 100, feats.iloc[-1]


# --------------------------------------------------------------------------------------------- CSS
CSS = f"""
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stApp {{ font-family: 'Inter', 'Source Sans Pro', system-ui, sans-serif; }}
[data-testid="stAppViewContainer"] {{
  background: radial-gradient(900px 520px at 92% -8%, rgba(255,61,154,.13), transparent 60%),
              radial-gradient(700px 420px at -5% 105%, rgba(255,61,154,.07), transparent 60%), {BG};
}}
[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stSidebar"] {{ display: none; }}
[data-testid="collapsedControl"] {{ display: none; }}
footer {{ visibility: hidden; }}
.block-container {{ padding-top: 2.4rem; padding-bottom: 3rem; max-width: 1180px; }}
h1, h2, h3, h4 {{ letter-spacing: -0.01em; }}

/* hero */
.hero {{ border: 1px solid {hex_rgba(PINK, .28)}; border-radius: 22px; padding: 28px 32px; margin-bottom: 18px;
  background: linear-gradient(135deg, {hex_rgba(PINK, .17)}, {hex_rgba(CARD, .92)} 58%); }}
.hero-badge {{ display:inline-block; font-size: 11px; letter-spacing: .14em; font-weight: 700; color: {PINK_SOFT};
  border: 1px solid {hex_rgba(PINK, .4)}; padding: 4px 12px; border-radius: 999px; margin-bottom: 14px; }}
.hero h1 {{ font-size: 2.5rem; font-weight: 800; margin: 0 0 8px 0; padding: 0; color: {TEXT}; line-height: 1.1; }}
.hero h1 span {{ background: linear-gradient(90deg, {PINK}, #FF9ACB); -webkit-background-clip: text; background-clip: text; color: transparent; }}
.hero-sub {{ color: #C9C9D8; font-size: 1.04rem; max-width: 760px; margin: 0 0 16px 0; line-height: 1.55; }}
.hero-sub b {{ color: {TEXT}; }}
.hero-points span {{ display:inline-block; margin: 0 10px 6px 0; padding: 6px 14px; border-radius: 10px; font-size: 13px; font-weight: 600;
  color: {TEXT}; background: rgba(255,255,255,.05); border: 1px solid {LINE}; }}

/* cards */
.kpi, .panel, .step {{ background: {CARD}; border: 1px solid {LINE}; border-radius: 16px; padding: 16px 18px; height: 100%; }}
.panel {{ padding: 20px 22px; }}
.kpi-label {{ font-size: 11.5px; letter-spacing: .09em; text-transform: uppercase; color: {MUTED}; font-weight: 600; }}
.kpi-value {{ font-size: 1.7rem; font-weight: 700; color: {TEXT}; margin-top: 4px; line-height: 1.15; }}
.kpi-sub {{ font-size: 13px; font-weight: 600; margin-top: 4px; }}
.kpi-note {{ font-size: 12.5px; color: {MUTED}; line-height: 1.5; }}
.pill {{ display:inline-block; font-size: 12px; font-weight: 700; padding: 4px 12px; border-radius: 999px; border: 1px solid; }}
.risk-title {{ font-size: 2rem; font-weight: 800; letter-spacing: .02em; margin: 2px 0 0 0; }}
.risk-head {{ font-size: 1.05rem; font-weight: 600; color: {TEXT}; margin-bottom: 6px; }}
.risk-text {{ font-size: 13.5px; color: #B9B9CB; line-height: 1.55; margin: 0 0 8px 0; }}
.risk-hit {{ font-size: 12.5px; color: {PINK_SOFT}; margin: 0 0 6px 0; }}
.row-sep {{ height: 1px; background: {LINE}; margin: 12px 0; }}
.bar {{ height: 10px; background: #1B1B29; border-radius: 99px; overflow: hidden; }}
.bar > div {{ height: 100%; border-radius: 99px; }}
.bar-scale {{ display:flex; justify-content: space-between; font-size: 11px; color: {MUTED}; margin-top: 4px; }}
.banner {{ border: 1px solid; border-radius: 14px; padding: 12px 16px; font-size: 14px; color: #E6E6F0; margin: 8px 0 14px 0; line-height: 1.5; }}
.status-bar {{ display:flex; align-items:center; gap:10px; flex-wrap: wrap; font-size: 13px; color: {MUTED}; padding-top: 6px; }}
.dot {{ width: 9px; height: 9px; border-radius: 50%; display:inline-block; }}
.step-num {{ width: 30px; height: 30px; border-radius: 50%; background: {hex_rgba(PINK, .18)}; color: {PINK_SOFT}; font-weight: 800;
  display:flex; align-items:center; justify-content:center; margin-bottom: 10px; }}
.step-title {{ font-weight: 700; color: {TEXT}; margin-bottom: 4px; }}
.section-title {{ font-size: 1.25rem; font-weight: 700; margin: 26px 0 2px 0; color: {TEXT}; }}
.section-sub {{ font-size: 13.5px; color: {MUTED}; margin: 0 0 12px 0; }}
.disclaimer {{ font-size: 12px; color: #6F6F86; text-align: center; margin-top: 30px; line-height: 1.6; }}

/* streamlit widgets */
.stTabs [data-baseweb="tab-list"] {{ gap: 4px; border-bottom: 1px solid {LINE}; flex-wrap: wrap; }}
.stTabs [data-baseweb="tab"] {{ height: 46px; padding: 0 16px; color: {MUTED}; font-weight: 600; background: transparent; }}
.stTabs [aria-selected="true"] {{ color: {TEXT} !important; }}
.stTabs [data-baseweb="tab-highlight"] {{ background-color: {PINK} !important; height: 3px; }}
.stButton > button[kind="primary"], button[data-testid="stBaseButton-primary"] {{
  background: linear-gradient(90deg, {PINK}, #FF5FAE); border: 0; color: #fff; font-weight: 700; border-radius: 12px; padding: .5rem 1.2rem; }}
.stButton > button[kind="primary"]:hover, button[data-testid="stBaseButton-primary"]:hover {{ filter: brightness(1.1); }}
.stButton > button[kind="secondary"], button[data-testid="stBaseButton-secondary"] {{
  border: 1px solid {LINE}; border-radius: 12px; background: {CARD}; color: {TEXT}; font-weight: 600; }}
[data-testid="stExpander"] {{ border: 1px solid {LINE}; border-radius: 14px; background: {CARD}; }}
[data-testid="stVerticalBlockBorderWrapper"] {{ border-radius: 16px; }}
[data-testid="stMetric"] {{ background: {CARD}; border: 1px solid {LINE}; border-radius: 14px; padding: 12px 16px; }}
div[role="radiogroup"] label {{ color: {TEXT}; }}
a {{ color: {PINK_SOFT}; }}
"""
