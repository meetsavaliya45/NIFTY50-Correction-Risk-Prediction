from __future__ import annotations

import json
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from live_data import MARKET_TZ, calculate_reference_levels, fetch_latest_market_data

import ui_helpers as ui
from ui_helpers import (BG, LINE, TEXT, MUTED, PINK, PINK_SOFT, LOW, MOD, HIGH, BAND_COLORS, hex_rgba, html)

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
MODELS = ROOT / "models"

# Set to False to go back to "click the button to fetch" behaviour.
AUTO_FETCH_ON_OPEN = True
LIVE_CACHE_TTL_SECONDS = 600  # repeat visits within 10 minutes reuse one Yahoo Finance download

st.set_page_config(
    page_title="NIFTY 50 Correction Radar",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="collapsed",
)
st.markdown(f"<style>{ui.CSS}</style>", unsafe_allow_html=True)

FEATURES = [
    "nifty_return_5d", "nifty_return_20d", "nifty_return_60d",
    "drawdown", "days_since_peak", "max_drawdown_20d",
    "vix_close_change_1d", "vix_close_pct_change_1d",
    "usdinr_return_5d_lag1",
]


# ------------------------------------------------------------------------------------------------ loaders (unchanged)
@st.cache_data
def load_data():
    df = pd.read_csv(DATA / "nifty50_final_model_ready.csv", parse_dates=["Date"])
    df = df.sort_values("Date").reset_index(drop=True)
    missing = [c for c in ["Date", "correction_within_20d", *FEATURES] if c not in df.columns]
    if missing:
        raise ValueError(f"Required columns missing from model-ready CSV: {missing}")
    return df


@st.cache_data
def load_predictions():
    p = pd.read_csv(DATA / "test_set_predictions.csv", parse_dates=["Date"])
    return p.sort_values("Date").reset_index(drop=True)


@st.cache_data
def load_metrics():
    return pd.read_csv(DATA / "final_test_metrics.csv")


@st.cache_data
def load_importance():
    return pd.read_csv(DATA / "permutation_feature_importance.csv")


@st.cache_resource
def load_model():
    return joblib.load(MODELS / "nifty50_correction_model.joblib")


@st.cache_data
def load_metadata():
    return json.loads((MODELS / "model_metadata.json").read_text(encoding="utf-8"))


def risk_band(pct: float) -> str:
    return ui.risk_band(pct)  # same 35 / 60 bands as before


def explain_lr(model, row: pd.DataFrame):
    """Return feature contributions for the fitted LR pipeline, when structure matches. (unchanged)"""
    try:
        imputer = model.named_steps["imputer"]
        scaler = model.named_steps["scaler"]
        classifier = model.named_steps["model"]
        x = imputer.transform(row[FEATURES])
        x_scaled = scaler.transform(x)
        coefs = classifier.coef_[0]
        contributions = x_scaled[0][:len(FEATURES)] * coefs[:len(FEATURES)]
        result = pd.DataFrame({"Feature": FEATURES, "Contribution": contributions})
        return result.sort_values("Contribution", ascending=False)
    except Exception:
        return pd.DataFrame(columns=["Feature", "Contribution"])


def pct(x):
    return f"{x:.2f}%"


try:
    df = load_data()
    predictions = load_predictions()
    metrics = load_metrics().iloc[0]
    importance = load_importance()
    model = load_model()
    metadata = load_metadata()
except Exception as exc:
    st.error(f"Dashboard data/model could not be loaded: {exc}")
    st.stop()

latest = df.iloc[-1]
latest_date = pd.Timestamp(latest["Date"])
decision_threshold = float(metadata.get("decision_threshold", 0.585)) * 100


# ------------------------------------------------------------------------------------------------ live pipeline
@st.cache_data(ttl=LIVE_CACHE_TTL_SECONDS, show_spinner=False)
def _fetch_cached():
    """Same `fetch_latest_market_data()` as before; only wrapped so quick repeat visits share one download."""
    result = fetch_latest_market_data()
    return result, datetime.now(MARKET_TZ).strftime("%d %b %Y, %H:%M IST")


def run_live_estimate(force: bool = False) -> None:
    try:
        if force:
            _fetch_cached.clear()
        with st.spinner("Retrieving NIFTY 50, India VIX and USD/INR data and calculating model features..."):
            (live_raw, live_history, live_row, live_diagnostics), fetched_at = _fetch_cached()
            live_probability = float(model.predict_proba(live_row[FEATURES])[:, 1][0]) * 100
            st.session_state["live_result"] = {
                "date": pd.Timestamp(live_raw["date"].iloc[-1]).strftime("%Y-%m-%d"),
                "probability": live_probability,
                "band": risk_band(live_probability),
                "raw_tail": live_raw.tail(5).copy(),
                "feature_row": live_row.copy(),
                "diagnostics": live_diagnostics,
                # additions used only by the new visuals
                "raw": live_raw.copy(),
                "history": live_history.copy(),
                "fetched_at": fetched_at,
            }
            st.session_state.pop("live_error", None)
    except Exception as exc:
        st.session_state["live_error"] = str(exc)
        st.session_state.pop("live_result", None)


if AUTO_FETCH_ON_OPEN and "live_result" not in st.session_state and "live_error" not in st.session_state:
    run_live_estimate()


# ------------------------------------------------------------------------------------------------ small UI utilities
@contextmanager
def guard(name: str):
    """A failure in one section should never blank the whole dashboard."""
    try:
        yield
    except Exception as exc:  # noqa: BLE001
        st.warning(f"{name} is temporarily unavailable ({type(exc).__name__}).")


def show_chart(fig) -> None:
    cfg = {"displayModeBar": False}
    for kwargs in ({"use_container_width": True, "theme": None}, {"width": "stretch", "theme": None},
                   {"use_container_width": True}, {}):
        try:
            st.plotly_chart(fig, config=cfg, **kwargs)
            return
        except TypeError:
            continue


def show_table(frame: pd.DataFrame) -> None:
    for kwargs in ({"use_container_width": True, "hide_index": True}, {"width": "stretch", "hide_index": True}, {"hide_index": True}):
        try:
            st.dataframe(frame, **kwargs)
            return
        except TypeError:
            continue


def section(title: str, sub: str = "") -> None:
    st.markdown(html(f'<div class="section-title">{title}</div>' + (f'<div class="section-sub">{sub}</div>' if sub else "")),
                unsafe_allow_html=True)


def style(fig, height=340, legend=False):
    fig.update_layout(
        template="plotly_dark", height=height, margin=dict(l=6, r=6, t=18, b=6),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", showlegend=legend,
        font=dict(color="#C9C9D6", family="Inter, sans-serif", size=12),
        hoverlabel=dict(bgcolor="#1B1B29", font_color=TEXT, bordercolor=LINE),
        legend=dict(orientation="h", y=1.12, x=0, font=dict(size=11)),
    )
    fig.update_xaxes(showgrid=False, zeroline=False, linecolor=LINE)
    fig.update_yaxes(gridcolor="rgba(255,255,255,0.06)", zeroline=False, linecolor=LINE)
    return fig


RANGES = {"3M": 63, "6M": 126, "1Y": 252, "3Y": 756, "5Y": 1260, "All": None}


def range_picker(key: str, options=("3M", "6M", "1Y", "3Y"), default="1Y"):
    opts = list(options)
    choice = st.radio("Range", opts, index=opts.index(default), horizontal=True, key=key, label_visibility="collapsed")
    return RANGES[choice]


def last_two(series: pd.Series):
    s = pd.to_numeric(series, errors="coerce").dropna()
    if len(s) == 0:
        return np.nan, np.nan
    return float(s.iloc[-1]), (float(s.iloc[-2]) if len(s) > 1 else np.nan)


# ------------------------------------------------------------------------------------------------ figures
def gauge_fig(score: float, color: str):
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=score,
        number={"suffix": "%", "valueformat": ".1f", "font": {"size": 54, "color": TEXT}},
        gauge={
            "axis": {"range": [0, 100], "tickvals": [0, 35, 60, 100], "tickcolor": "#55556A", "tickfont": {"color": MUTED, "size": 11}},
            "bar": {"color": color, "thickness": 0.30}, "bgcolor": "rgba(0,0,0,0)", "borderwidth": 0,
            "steps": [{"range": [0, 35], "color": hex_rgba(LOW, .16)}, {"range": [35, 60], "color": hex_rgba(MOD, .16)},
                      {"range": [60, 100], "color": hex_rgba(HIGH, .18)}],
            "threshold": {"line": {"color": PINK, "width": 4}, "thickness": 0.85, "value": decision_threshold},
        }))
    style(fig, height=290)
    fig.update_layout(margin=dict(l=24, r=24, t=24, b=0))
    return fig


def price_fig(history: pd.DataFrame, rows):
    """Plot the same per-observation 252-row peak and 90% threshold used by the target."""
    h = history[["date", "nifty50_close"]].copy()
    levels = calculate_reference_levels(h["nifty50_close"])
    h["reference_peak"] = levels["reference_peak"].to_numpy()
    h["correction_threshold_price"] = levels["correction_threshold_price"].to_numpy()
    if rows:
        h = h.tail(rows)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=h["date"], y=h["reference_peak"], name="Rolling 252-observation reference peak", mode="lines",
                             line=dict(color="rgba(201,201,214,.55)", width=1.4, dash="dash")))
    fig.add_trace(go.Scatter(x=h["date"], y=h["correction_threshold_price"], name="90% of reference peak", mode="lines",
                             line=dict(color=HIGH, width=1.6, dash="dot")))
    fig.add_trace(go.Scatter(x=h["date"], y=h["nifty50_close"], name="NIFTY 50 close", mode="lines",
                             line=dict(color=PINK, width=2.6)))
    lo, hi = float(h["correction_threshold_price"].min()), float(h["reference_peak"].max())
    style(fig, height=360, legend=True)
    fig.update_yaxes(range=[lo * 0.985, hi * 1.015], tickformat=",.0f")
    return fig


def line_fig(frame: pd.DataFrame, x: str, cols, height=300):
    fig = go.Figure()
    for col, name, color in cols:
        fig.add_trace(go.Scatter(x=frame[x], y=frame[col], name=name, mode="lines", line=dict(color=color, width=2)))
    return style(fig, height=height, legend=len(cols) > 1)


def contribution_fig(frame: pd.DataFrame, color: str):
    f = ui.explain_table(frame)
    fig = go.Figure(go.Bar(x=f["Contribution"], y=f["Label"], orientation="h", marker=dict(color=color)))
    style(fig, height=190)
    fig.update_layout(margin=dict(l=6, r=6, t=6, b=6))
    return fig


def trend_fig(p: pd.DataFrame):
    fig = go.Figure()
    fig.add_hrect(y0=0, y1=ui.BAND_LOW_MAX, fillcolor=hex_rgba(LOW, .06), line_width=0, layer="below")
    fig.add_hrect(y0=ui.BAND_LOW_MAX, y1=ui.BAND_HIGH_MIN, fillcolor=hex_rgba(MOD, .06), line_width=0, layer="below")
    fig.add_hrect(y0=ui.BAND_HIGH_MIN, y1=100, fillcolor=hex_rgba(HIGH, .07), line_width=0, layer="below")
    for s, e in ui.contiguous_segments(p["Date"], p["Actual_correction_within_20d"]):
        fig.add_vrect(x0=str(s.date()), x1=str(e.date()), fillcolor="rgba(255,255,255,.10)", line_width=0, layer="below")
    fig.add_trace(go.Scatter(x=p["Date"], y=p["Correction_probability_pct"], mode="lines", name="Model-estimated probability",
                             line=dict(color=PINK, width=2.4), fill="tozeroy", fillcolor=hex_rgba(PINK, .14)))
    fig.add_hline(y=decision_threshold, line_dash="dot", line_color=PINK_SOFT, line_width=1.2,
                  annotation_text=f"signal line {decision_threshold:.1f}%", annotation_position="top left",
                  annotation_font_color=PINK_SOFT)
    style(fig, height=380)
    fig.update_yaxes(range=[0, 100], title="Probability (%)")
    return fig


def donut_fig(counts: pd.Series):
    fig = go.Figure(go.Pie(labels=list(counts.index), values=list(counts.values), hole=0.66, sort=False,
                           marker=dict(colors=[BAND_COLORS[b] for b in counts.index], line=dict(color=BG, width=3)),
                           textinfo="percent", textfont=dict(color="#fff")))
    style(fig, height=260, legend=True)
    fig.update_layout(margin=dict(l=6, r=6, t=6, b=6), legend=dict(orientation="h", y=-0.05, x=0.15))
    return fig


def confusion_fig(cm: np.ndarray):
    fig = go.Figure(go.Heatmap(z=cm, x=["Predicted: No signal", "Predicted: Signal"], y=["Actual: No correction", "Actual: Correction"],
                               text=cm.astype(str), texttemplate="%{text}", textfont=dict(size=22, color="#fff"),
                               colorscale=[[0, "#15151F"], [1, PINK]], showscale=False, xgap=4, ygap=4))
    style(fig, height=300)
    fig.update_yaxes(autorange="reversed")
    return fig


def importance_fig(imp: pd.DataFrame):
    f = imp.sort_values("Importance_mean", ascending=True).copy()
    f["Label"] = f["Feature"].map(ui.FRIENDLY).fillna(f["Feature"])
    colors = [PINK if v > 0 else "#4A4A5E" for v in f["Importance_mean"]]
    fig = go.Figure(go.Bar(x=f["Importance_mean"], y=f["Label"], orientation="h", marker=dict(color=colors),
                           error_x=dict(type="data", array=list(f["Importance_std"]), color="#8B8BA0", thickness=1)))
    style(fig, height=380)
    fig.update_xaxes(title="Drop in test PR-AUC when the input is scrambled")
    return fig


def stress_fig(curve: pd.DataFrame):
    fig = go.Figure()
    fig.add_hrect(y0=ui.BAND_HIGH_MIN, y1=100, fillcolor=hex_rgba(HIGH, .07), line_width=0, layer="below")
    fig.add_hrect(y0=ui.BAND_LOW_MAX, y1=ui.BAND_HIGH_MIN, fillcolor=hex_rgba(MOD, .06), line_width=0, layer="below")
    fig.add_hrect(y0=0, y1=ui.BAND_LOW_MAX, fillcolor=hex_rgba(LOW, .06), line_width=0, layer="below")
    fig.add_trace(go.Scatter(x=curve["move"], y=curve["prob"], mode="lines+markers", name="Model score",
                             line=dict(color=PINK, width=2.6), marker=dict(size=6)))
    style(fig, height=320)
    fig.update_yaxes(range=[0, 100], title="Model score (%)")
    fig.update_xaxes(title="NIFTY move in the next session (%)", zeroline=True, zerolinecolor="#55556A")
    return fig


@st.cache_data(show_spinner=False)
def _stress_curve(live_raw: pd.DataFrame, vix_level: float, last_date: str, _model=None) -> pd.DataFrame:
    rows = []
    for mv in [x / 2 for x in range(-16, 9)]:  # -8.0% ... +4.0% in 0.5 steps
        prob, _ = ui.scenario_probability(_model, live_raw, mv, vix_level)
        rows.append({"move": mv, "prob": prob})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ page header + tabs
st.markdown(ui.hero_html(), unsafe_allow_html=True)

tab_over, tab_trend, tab_health, tab_what, tab_model, tab_how = st.tabs(
    ["Overview", "Risk Trend", "Market Health", "What-If", "Model Insights", "How It Works"]
)

reliability = ui.band_reliability(predictions)

# ============================================================================================ OVERVIEW
with tab_over:
    c_status, c_btn = st.columns([4, 1])
    with c_btn:
        refresh_clicked = st.button("Refresh data", type="primary")
    if refresh_clicked:
        run_live_estimate(force=True)

    live_result = st.session_state.get("live_result")
    live_error = st.session_state.get("live_error")

    with c_status:
        if live_result:
            age = (pd.Timestamp(datetime.now(MARKET_TZ).date()) - pd.Timestamp(live_result["date"])).days
            dot = LOW if age <= 3 else MOD
            note = "" if age <= 3 else " &middot; older than usual, markets may have been closed"
            st.markdown(html(f'<div class="status-bar"><span class="dot" style="background:{dot}"></span>'
                             f'<span>Latest completed NIFTY session: <b style="color:{TEXT}">{pd.Timestamp(live_result["date"]):%d %b %Y}</b> close{note}</span>'
                             f'<span>&middot; retrieved {live_result["fetched_at"]}</span></div>'), unsafe_allow_html=True)
        else:
            st.markdown(html(f'<div class="status-bar"><span class="dot" style="background:{HIGH}"></span>'
                             f'<span>Live data unavailable. Showing the last stored reading from {latest_date:%d %b %Y}.</span></div>'),
                        unsafe_allow_html=True)

    if live_error:
        st.error(f"Live estimate unavailable: {live_error}")

    if live_result:
        score = live_result["probability"]
        band = live_result["band"]
        live_row = live_result["feature_row"]
        raw = live_result["raw"]
        hist = live_result["history"]
        dd_live = float(live_row.iloc[0]["drawdown"])
        state = ui.market_state(dd_live)
        signal_on = score >= decision_threshold

        if state["in_correction"]:
            st.markdown(ui.correction_banner_html(state), unsafe_allow_html=True)

        rel = reliability.set_index("Band")
        hit_note = ""
        if band in rel.index and pd.notna(rel.loc[band, "Days"]) and rel.loc[band, "Days"] > 0:
            hit_note = (f"In the held-out test period, {rel.loc[band, 'Share']:.0%} of {band}-band days "
                        f"({int(rel.loc[band, 'Days'])} test observations) were followed by a 10%+ fall from the prediction date's fixed reference peak within 20 available observations.")

        left, right = st.columns([1.05, 1])
        with left:
            st.markdown(html('<div class="kpi-label" style="margin:10px 0 0 4px">Chance of a 10%+ correction in the next 20 available observations</div>'),
                        unsafe_allow_html=True)
            with guard("Risk gauge"):
                show_chart(gauge_fig(score, BAND_COLORS[band]))
            st.markdown(html(f'<div class="kpi-note" style="text-align:center;margin-top:-6px">Model-estimated probability &middot; '
                             f'pink marker = signal line ({decision_threshold:.1f}%) &middot; bands: Low &lt;35%, Moderate 35-60%, High &ge;60%</div>'),
                        unsafe_allow_html=True)
        with right:
            st.markdown(ui.risk_panel_html(score, band, signal_on, decision_threshold, state, hit_note), unsafe_allow_html=True)

        section("Market snapshot")
        nifty_c, nifty_p = last_two(raw["nifty50_close"])
        vix_c, vix_p = last_two(raw["india_vix_close"])
        fx_c, fx_p = last_two(raw["usd_inr_close"])
        k1, k2, k3, k4 = st.columns(4)
        with k1:
            chg = (nifty_c / nifty_p - 1) * 100 if pd.notna(nifty_p) else np.nan
            st.markdown(ui.kpi_card("NIFTY 50", f"{nifty_c:,.0f}", f"{chg:+.2f}% last session" if pd.notna(chg) else "",
                                    (LOW if chg >= 0 else HIGH) if pd.notna(chg) else MUTED), unsafe_allow_html=True)
        with k2:
            d = vix_c - vix_p if pd.notna(vix_p) else np.nan
            st.markdown(ui.kpi_card("India VIX", f"{vix_c:.2f}", f"{d:+.2f} last session" if pd.notna(d) else "",
                                    (HIGH if d > 0 else LOW) if pd.notna(d) else MUTED), unsafe_allow_html=True)
        with k3:
            if pd.notna(fx_c):
                d = (fx_c / fx_p - 1) * 100 if pd.notna(fx_p) else np.nan
                st.markdown(ui.kpi_card("USD / INR", f"{fx_c:.2f}", f"{d:+.2f}% last session" if pd.notna(d) else "",
                                        (HIGH if d > 0 else LOW) if pd.notna(d) else MUTED), unsafe_allow_html=True)
            else:
                st.markdown(ui.kpi_card("USD / INR", "n/a", "not retrieved"), unsafe_allow_html=True)
        with k4:
            st.markdown(ui.kpi_card("Below 252-observation reference peak", f"{abs(dd_live):.2f}%" if dd_live < 0 else "0.00%", state["label"], state["color"]),
                        unsafe_allow_html=True)

        section("NIFTY 50 versus its rolling reference peak", "For each date, the dashed line is the highest close in that date and the previous 251 available observations; the dotted line is 90% of that peak.")
        r_rows = range_picker("overview_range")
        with guard("Price chart"):
            show_chart(price_fig(hist, r_rows))

        section("What is driving the latest session's score?", "Inputs that push the model score up or down right now, based on the latest completed-session data above.")
        with guard("Score drivers"):
            contributions = explain_lr(model, live_row)
            if not contributions.empty:
                positive = contributions.nlargest(3, "Contribution").sort_values("Contribution")
                negative = contributions.nsmallest(3, "Contribution").sort_values("Contribution")
                a, b = st.columns(2)
                with a:
                    st.markdown(html(f'<div class="kpi-label" style="color:{HIGH}">Pushing the score up</div>'), unsafe_allow_html=True)
                    show_chart(contribution_fig(positive, HIGH))
                with b:
                    st.markdown(html(f'<div class="kpi-label" style="color:{LOW}">Pushing the score down</div>'), unsafe_allow_html=True)
                    show_chart(contribution_fig(negative, LOW))
                st.caption("These are Logistic Regression model contributions, not causal explanations.")
            else:
                st.info("Feature-level explanation is unavailable for the loaded model artifact.")

        for note in live_result["diagnostics"]:
            st.warning(note)
        with st.expander("Data details (retrieved observations and model inputs)"):
            st.markdown("**Latest retrieved market observations**")
            show_table(live_result["raw_tail"])
            st.markdown("**Features supplied to the model**")
            show_table(live_result["feature_row"])
        with st.expander("Last stored historical reading (not today's estimate)"):
            hs = float(model.predict_proba(df.iloc[[-1]][FEATURES])[:, 1][0]) * 100
            h1, h2, h3 = st.columns(3)
            h1.metric("Last historical model score", pct(hs))
            h2.metric("Historical risk category", risk_band(hs))
            h3.metric("Historical observation", latest_date.strftime("%d %b %Y"))
            st.caption("Retained for reference from the model-ready dataset. It is not today's market estimate.")
    else:
        # Fallback: the stored historical reading, clearly labelled as such.
        hs = float(model.predict_proba(df.iloc[[-1]][FEATURES])[:, 1][0]) * 100
        hb = risk_band(hs)
        st.markdown(html(f'<div class="banner" style="border-color:{hex_rgba(MOD, .5)};background:{hex_rgba(MOD, .08)}">'
                         f'<b style="color:{MOD}">Showing stored data, not today.</b> Live prices could not be retrieved, so this is the last reading '
                         f'from the dataset ({latest_date:%d %b %Y}). Use <b>Refresh data</b> to try again.</div>'), unsafe_allow_html=True)
        left, right = st.columns([1.05, 1])
        with left:
            with guard("Risk gauge"):
                show_chart(gauge_fig(hs, BAND_COLORS[hb]))
        with right:
            st.markdown(ui.risk_panel_html(hs, hb, hs >= decision_threshold, decision_threshold,
                                           ui.market_state(float(latest["drawdown"]))), unsafe_allow_html=True)
        section("Market condition indicators (stored)")
        a, b, c = st.columns(3)
        a.metric("NIFTY drawdown from 252-observation peak", f"{latest['drawdown']:.2f}%")
        b.metric("NIFTY 20-observation return", f"{latest['nifty_return_20d'] * 100:.2f}%")
        c.metric("India VIX 1-observation change", f"{latest['vix_close_change_1d']:.2f}")
        with guard("Score drivers"):
            contributions = explain_lr(model, df.iloc[[-1]])
            if not contributions.empty:
                section("What drove the stored score?")
                positive = contributions.nlargest(3, "Contribution").sort_values("Contribution")
                negative = contributions.nsmallest(3, "Contribution").sort_values("Contribution")
                a, b = st.columns(2)
                with a:
                    show_chart(contribution_fig(positive, HIGH))
                with b:
                    show_chart(contribution_fig(negative, LOW))

    with st.expander("How can this dashboard help me?"):
        st.markdown(
            "- **Overview:** the latest completed-session risk estimate, where NIFTY stands against its rolling 252-observation reference peak, and what is driving the score.\n"
            "- **Risk Trend:** how the model's score behaved on data it had never seen, and how often each risk band was followed by a correction.\n"
            "- **Market Health:** plain-language indicator cards plus history for drawdown, momentum, volatility and the rupee.\n"
            "- **What-If:** see how the score would change if the next session moved up or down.\n"
            "- **Model Insights / How It Works:** the evaluation results and the methodology."
        )

# ============================================================================================ RISK TREND
with tab_trend:
    section("How the risk score behaved on unseen data",
            "Predictions on the untouched chronological test set (not in-sample predictions from the production model). "
            "Grey bands mark prediction dates when a 10%+ fall from that date’s fixed 252-observation reference peak actually followed within the next 20 available observations.")
    p = predictions.copy()
    t_rows = range_picker("trend_range", options=("6M", "1Y", "All"), default="All")
    ptail = p.tail(t_rows) if t_rows else p
    with guard("Risk trend chart"):
        show_chart(trend_fig(ptail))

    section("How reliable were the risk bands?",
            "Share of held-out test observations in each band that were followed by a close at least 10% below that prediction date’s fixed reference peak within the next 20 available observations.")
    cols = st.columns(3)
    for col, (_, r) in zip(cols, reliability.iterrows()):
        with col:
            n = int(r["Days"]) if pd.notna(r["Days"]) else 0
            share = f"{r['Share']:.0%}" if n else "n/a"
            followed = int(r["Followed by correction"]) if n else 0
            st.markdown(ui.kpi_card(f"{r['Band']} band", share, f"{n} days &middot; {followed} followed by a correction", BAND_COLORS[str(r["Band"])]),
                        unsafe_allow_html=True)
    notes = []
    small = [str(r["Band"]) for _, r in reliability.iterrows() if (pd.notna(r["Days"]) and r["Days"] < 100)]
    if small:
        notes.append(f"The {', '.join(small)} band has fewer than 100 test days, so its share is a rough guide only.")
    rs = reliability.set_index("Band")["Share"]
    if pd.notna(rs.get("Moderate")) and pd.notna(rs.get("Low")) and rs["Moderate"] <= rs["Low"]:
        notes.append("In this test period the Moderate band was not more reliable than the Low band, so treat the middle band as a rough guide.")
    notes.append("The score is a model-estimated probability and is not guaranteed to be calibrated.")
    st.caption(" ".join(notes))

    a, b = st.columns([1, 1.2])
    with a:
        section("Days in each band")
        counts = reliability.set_index("Band")["Days"].fillna(0)
        with guard("Band distribution"):
            show_chart(donut_fig(counts))
    with b:
        section("Reading this chart")
        st.markdown(
            "- The **pink line** is the model's estimated probability for each day.\n"
            "- **Green / amber / red zones** are the Low / Moderate / High display bands.\n"
            "- The **dotted pink line** is the model's signal threshold.\n"
            "- **Grey columns** mark prediction dates whose fixed reference-peak threshold was reached within the next 20 available observations.\n\n"
            "A good score line rises *before* the grey columns and falls back after them."
        )
    with st.expander("View recent test-period predictions"):
        show_table(p.tail(20))

# ============================================================================================ MARKET HEALTH
with tab_health:
    live_result = st.session_state.get("live_result")
    if live_result:
        r0 = live_result["feature_row"].iloc[0]
        _vc, _vp = last_two(live_result["raw"]["india_vix_close"])
        vals = {k: r0.get(k, np.nan) for k in FEATURES}
        vals["vix_level"] = _vc
        vals["vix_pct_change"] = r0.get("vix_close_pct_change_1d", np.nan)
        source_note = f"Live data as of {pd.Timestamp(live_result['date']):%d %b %Y}"
    else:
        vals = {k: latest.get(k, np.nan) for k in FEATURES}
        vals["vix_pct_change"] = latest.get("vix_close_pct_change_1d", np.nan)
        source_note = f"Stored dataset as of {latest_date:%d %b %Y} (live data unavailable)"
    section("Market health at a glance", f"{source_note}. Status labels are simple rules of thumb for readability, not model outputs.")
    cards = ui.health_cards(vals)
    for i in range(0, len(cards), 3):
        cols = st.columns(3)
        for col, c in zip(cols, cards[i:i + 3]):
            with col:
                st.markdown(ui.status_card(c), unsafe_allow_html=True)
        st.markdown('<div style="height:10px"></div>', unsafe_allow_html=True)

    section("Indicator history", "Pick an indicator and a time range. History comes from the frozen model-ready dataset.")
    ind = st.radio("Indicator", ["Distance below 252-observation reference peak", "Worst 20-observation dip", "NIFTY returns", "India VIX change", "USD/INR move"],
                   horizontal=True, label_visibility="collapsed", key="health_indicator")
    hrows = range_picker("health_range", options=("1Y", "3Y", "5Y", "All"), default="3Y")
    dfh = df.tail(hrows) if hrows else df
    with guard("Indicator history"):
        if ind == "Distance below 252-observation reference peak":
            fig = line_fig(dfh, "Date", [("drawdown", "Distance below 252-observation reference peak (%)", PINK)])
            fig.add_hline(y=-10, line_dash="dot", line_color=HIGH, annotation_text="10% correction line", annotation_font_color=HIGH)
        elif ind == "Worst 20-observation dip":
            fig = line_fig(dfh, "Date", [("max_drawdown_20d", "Worst dip, last 20 observations (%)", PINK)])
        elif ind == "NIFTY returns":
            tmp = dfh.copy()
            for k in ("nifty_return_5d", "nifty_return_20d", "nifty_return_60d"):
                tmp[k] = tmp[k] * 100
            fig = line_fig(tmp, "Date", [("nifty_return_5d", "5-session", "#9AD1FF"), ("nifty_return_20d", "20-session", PINK_SOFT),
                                         ("nifty_return_60d", "60-session", "#FFFFFF")])
        elif ind == "India VIX change":
            fig = line_fig(dfh, "Date", [("vix_close_pct_change_1d", "India VIX 1-day change (%)", PINK)])
        else:
            tmp = dfh.copy()
            tmp["usdinr_return_5d_lag1"] = tmp["usdinr_return_5d_lag1"] * 100
            fig = line_fig(tmp, "Date", [("usdinr_return_5d_lag1", "USD/INR 5-session move, lagged (%)", PINK)])
        show_chart(fig)

    if live_result:
        section("Live market levels", "Last year of daily closes retrieved from Yahoo Finance.")
        raw1 = live_result["raw"].tail(252)
        a, b, c = st.columns(3)
        for col, key, name, color in ((a, "nifty50_close", "NIFTY 50", PINK), (b, "india_vix_close", "India VIX", "#FFB3D9"),
                                      (c, "usd_inr_close", "USD/INR", "#B8B8CC")):
            with col:
                st.markdown(html(f'<div class="kpi-label">{name}</div>'), unsafe_allow_html=True)
                with guard(name):
                    show_chart(line_fig(raw1.dropna(subset=[key]), "date", [(key, name, color)], height=220))
    else:
        st.info("The model-ready CSV contains engineered indicators rather than raw closing levels. Live levels appear here when market data can be retrieved.")

# ============================================================================================ WHAT-IF
with tab_what:
    live_result = st.session_state.get("live_result")
    section("What if the next session moves?", "Explore how the model score would change after one hypothetical trading session. Illustrative only, not a forecast.")
    if not live_result:
        st.info("This tool needs live market data. Press **Refresh data** on the Overview tab once data can be retrieved.")
    else:
        raw = live_result["raw"]
        cur_vix, _ = last_two(raw["india_vix_close"])
        a, b = st.columns(2)
        with a:
            move = st.slider("NIFTY 50 move in the next session (%)", -10.0, 6.0, -3.0, 0.5)
        with b:
            vix_default = float(min(60.0, max(8.0, round(cur_vix * 2) / 2)))
            vix_in = st.slider("India VIX close in the next session", 8.0, 60.0, vix_default, 0.5)
        with guard("What-if scoring"):
            prob, feat = ui.scenario_probability(model, raw, move, vix_in)
            sb = risk_band(prob)
            sstate = ui.market_state(float(feat["drawdown"]))
            now = live_result["probability"]
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                st.markdown(ui.kpi_card("Scenario score", f"{prob:.1f}%", f"{sb} risk", BAND_COLORS[sb]), unsafe_allow_html=True)
            with c2:
                st.markdown(ui.kpi_card("Today's score", f"{now:.1f}%", f"{prob - now:+.1f} points in this scenario", HIGH if prob > now else LOW),
                            unsafe_allow_html=True)
            with c3:
                st.markdown(ui.kpi_card("Distance below 252-observation reference peak", f"{abs(float(feat['drawdown'])):.2f}%", sstate["label"], sstate["color"]),
                            unsafe_allow_html=True)
            with c4:
                on = prob >= decision_threshold
                st.markdown(ui.kpi_card("Model signal", "ON" if on else "OFF", f"signal line {decision_threshold:.1f}%", HIGH if on else LOW),
                            unsafe_allow_html=True)
            section("Score across different moves", "Same India VIX as selected above; NIFTY move varies from -8% to +4%.")
            curve = _stress_curve(raw, float(vix_in), live_result["date"], _model=model)
            show_chart(stress_fig(curve))
        st.caption("How it works: one hypothetical session is appended to the real recent history, the same nine features are recomputed and the saved model "
                   "scores them. The USD/INR input is lagged by one session in the model, so a hypothetical rupee move cannot change the score and is not offered.")

# ============================================================================================ MODEL INSIGHTS
with tab_model:
    cm = ui.confusion_from_predictions(predictions)
    fa, missed, hit = int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
    top_feature = importance.sort_values("Importance_mean", ascending=False).iloc[0]["Feature"]
    section("Final chronological holdout performance", "Measured on data the model never saw while it was being built.")
    st.markdown(html(f"""<div class="panel" style="margin-bottom:12px"><div class="kpi-label">In plain English</div>
      <p class="risk-text" style="margin-top:6px">When the model raised a correction-risk signal, a 10%+ correction followed about
      <b style="color:{TEXT}">{metrics['precision']:.0%}</b> of the time (precision). It caught about <b style="color:{TEXT}">{metrics['recall']:.0%}</b> of the corrections that did happen (recall).
      The trade-off was <b style="color:{TEXT}">{fa} false alarms</b> against <b style="color:{TEXT}">{missed} missed corrections</b>. The model leans mostly on
      <b style="color:{PINK_SOFT}">{ui.FRIENDLY.get(top_feature, top_feature).lower()}</b>.</p></div>"""), unsafe_allow_html=True)
    r1 = st.columns(4)
    vals1 = [("Precision", f"{metrics['precision']:.1%}"), ("Recall", f"{metrics['recall']:.1%}"),
             ("F1-score", f"{metrics['f1']:.3f}"), ("PR-AUC", f"{metrics['pr_auc']:.3f}")]
    for col, (k, v) in zip(r1, vals1):
        with col:
            st.markdown(ui.kpi_card(k, v), unsafe_allow_html=True)
    st.markdown('<div style="height:10px"></div>', unsafe_allow_html=True)
    r2 = st.columns(4)
    vals2 = [("Accuracy", f"{metrics['accuracy']:.1%}"), ("ROC-AUC", f"{metrics['roc_auc']:.3f}"),
             ("Brier score", f"{metrics['brier_score']:.3f}"), ("Test observations", f"{int(metrics['test_rows']):,}")]
    for col, (k, v) in zip(r2, vals2):
        with col:
            st.markdown(ui.kpi_card(k, v), unsafe_allow_html=True)

    a, b = st.columns(2)
    with a:
        section("Confusion matrix")
        with guard("Confusion matrix"):
            show_chart(confusion_fig(cm))
        st.caption(f"{fa} false alarms · {missed} missed positive cases · {hit} correctly identified positive cases.")
    with b:
        section("What the model relies on")
        with guard("Feature importance"):
            show_chart(importance_fig(importance))
        st.caption("Permutation importance measures predictive reliance in this evaluation; it does not imply causation.")

    with st.expander("Validation and model configuration"):
        st.markdown(
            f"- Selected model: **{metadata['selected_model']}**\n"
            f"- Binary decision threshold: **{metadata['decision_threshold']:.3f}**\n"
            f"- Production model fit rows: **{metadata['production_model_fit_rows']:,}**\n"
            f"- Production model data end date: **{metadata['production_model_fit_end_date']}**\n"
            f"- Validation: {metadata['validation_protocol']}\n"
            "- Display risk bands: Low <35%; Moderate 35% to <60%; High ≥60%.\n"
            "- Display risk bands and the binary decision threshold are different concepts."
        )

# ============================================================================================ HOW IT WORKS
with tab_how:
    section("How the radar works")
    s1, s2, s3 = st.columns(3)
    with s1:
        st.markdown(ui.step_card("1", "Collect", "Recent daily closes for NIFTY 50, India VIX and USD/INR are retrieved from Yahoo Finance."), unsafe_allow_html=True)
    with s2:
        st.markdown(ui.step_card("2", "Measure", "Nine indicators are calculated: NIFTY returns and drawdowns from the rolling reference peak, India VIX changes and lagged USD/INR movement."),
                    unsafe_allow_html=True)
    with s3:
        st.markdown(ui.step_card("3", "Score", "A Logistic Regression model, trained on history, turns the indicators into a probability and a Low / Moderate / High label."),
                    unsafe_allow_html=True)

    section("What does the model estimate?")
    st.write(
        "For each eligible observation t, the model estimates whether NIFTY 50 may close "
        "at least 10% below the reference peak fixed at t within the next 20 available "
        "market observations. The reference peak is the maximum NIFTY 50 close from t-251 "
        "through t (252 observations, including t)."
    )
    a, b = st.columns(2)
    with a:
        st.markdown(
            """
            **Target construction**
            - Reference peak at prediction date t: highest NIFTY 50 close from t-251 through t (252 available observations, including t).
            - Correction threshold: 90% of that reference peak, fixed at prediction date t; it does not roll forward during the 20-observation horizon.
            - Positive label: the current close is above the threshold, and at least one of the next 20 available observations closes at or below that fixed threshold.
            - Observations already at or below the threshold are excluded from the model-ready onset-prediction dataset.
            - The final 20 observations cannot receive a complete forward-looking label.

            **Evaluation**
            - Five expanding-window time-series folds within the development period.
            - 20-observation gaps to reduce target-horizon overlap.
            - Model selection and threshold selection from pooled out-of-fold predictions.
            - Final chronological test set of 441 observations, 8 July 2024 to 5 November 2026.
            """
        )
    with b:
        st.markdown(
            """
            **Important limitations**
            - Probability estimates are not guaranteed to be calibrated.
            - Test precision was moderate; false alarms were more common than missed positive cases.
            - Historical performance may not persist across market regimes.
            - If NIFTY is already at or below 90% of its rolling 252-observation reference peak, that observation is excluded from model training; the model is designed to anticipate correction onset.
            - Live data comes from Yahoo Finance and may be delayed, incomplete or revised.
            - The model is not a trading system and does not provide investment advice.
            """
        )
    section("Model input definitions")
    definitions = pd.DataFrame([
        [ui.FRIENDLY["nifty_return_5d"] + " / 20 / 60", "Close today divided by close k available rows earlier, minus 1."],
        [ui.FRIENDLY["drawdown"], "Percentage difference between the close at t and the highest close from t-251 through t (252 available observations)."],
        [ui.FRIENDLY["days_since_peak"], "Available market observations since the most recent occurrence of the maximum close in the rolling 252-observation window."],
        [ui.FRIENDLY["max_drawdown_20d"], "Worst peak-to-trough drawdown within the trailing 20 observations."],
        [ui.FRIENDLY["vix_close_change_1d"], "India VIX close minus previous available row's close."],
        [ui.FRIENDLY["vix_close_pct_change_1d"], "India VIX percentage change from previous available row."],
        [ui.FRIENDLY["usdinr_return_5d_lag1"], "USD/INR 5-row return shifted by one row to address close-timestamp uncertainty."],
    ], columns=["Indicator", "Definition"])
    show_table(definitions)
    with st.expander("Glossary"):
        st.markdown(
            "- **Correction threshold:** 90% of the fixed rolling 252-observation reference peak recorded on a prediction date.\n"
            "- **Drawdown:** how far the index is below its high, in percent.\n"
            "- **India VIX:** an index of expected near-term volatility, often called the fear gauge.\n"
            "- **Session / observation:** one trading day in the dataset.\n"
            "- **Precision / recall:** how often a signal was right / how many real corrections were caught.\n"
            "- **PR-AUC, ROC-AUC, Brier score:** standard measures of how well scores rank and match outcomes."
        )

st.markdown(html('<div class="disclaimer">Educational research prototype &middot; Live quotes depend on Yahoo Finance availability &middot; '
                 'Model-estimated probabilities are uncertain &middot; Not investment advice.</div>'), unsafe_allow_html=True)
