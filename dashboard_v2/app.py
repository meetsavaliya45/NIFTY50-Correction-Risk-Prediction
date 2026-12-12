from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from live_data import FEATURES as LIVE_FEATURES, fetch_latest_market_data

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
MODELS = ROOT / "models"

st.set_page_config(
    page_title="NIFTY 50 Correction Radar",
    page_icon="📉",
    layout="wide",
    initial_sidebar_state="expanded",
)

FEATURES = [
    "nifty_return_5d", "nifty_return_20d", "nifty_return_60d",
    "drawdown", "days_since_peak", "max_drawdown_20d",
    "vix_close_change_1d", "vix_close_pct_change_1d",
    "usdinr_return_5d_lag1",
]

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
    p = p.sort_values("Date").reset_index(drop=True)
    return p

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
    if pct < 35:
        return "Low"
    if pct < 60:
        return "Moderate"
    return "High"

def explain_lr(model, row: pd.DataFrame):
    """Return feature contributions for the fitted LR pipeline, when structure matches."""
    try:
        imputer = model.named_steps["imputer"]
        scaler = model.named_steps["scaler"]
        classifier = model.named_steps["model"]
        x = imputer.transform(row[FEATURES])
        x_scaled = scaler.transform(x)
        coefs = classifier.coef_[0]
        # The final pipeline includes missingness-indicator columns after the 9 raw features.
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
model_end = pd.Timestamp(metadata["production_model_fit_end_date"])
freshness_days = (pd.Timestamp.now().normalize() - latest_date.normalize()).days

with st.sidebar:
    st.title("NIFTY 50")
    st.caption("Correction Radar")
    page = st.radio(
        "Navigate",
        ["Overview", "Risk Trend", "Market Health", "Model Insights", "How It Works"],
        label_visibility="collapsed",
    )
    st.divider()
    st.caption(f"Model data through **{latest_date:%d %b %Y}**")
    st.caption("Historical research dashboard · Not investment advice")

st.title("NIFTY 50 Correction Radar")
st.caption(
    "Estimates the likelihood of NIFTY 50 falling 10% or more below its recent peak "
    "within the next 20 available market observations."
)

if page == "Overview":
    st.subheader("Live market correction estimate")
    st.caption("Fetch the latest available daily market observations and score them with the saved Logistic Regression model.")

    if st.button("Fetch latest market data & predict", type="primary"):
        try:
            with st.spinner("Retrieving NIFTY 50, India VIX and USD/INR data and calculating model features..."):
                live_raw, live_history, live_row, live_diagnostics = fetch_latest_market_data()
                live_probability = float(model.predict_proba(live_row[FEATURES])[:, 1][0]) * 100
                st.session_state["live_result"] = {
                    "date": pd.Timestamp(live_raw["date"].iloc[-1]).strftime("%Y-%m-%d"),
                    "probability": live_probability,
                    "band": risk_band(live_probability),
                    "raw_tail": live_raw.tail(5).copy(),
                    "feature_row": live_row.copy(),
                    "diagnostics": live_diagnostics,
                }
        except Exception as exc:
            st.error(f"Live estimate unavailable: {exc}")
            st.session_state.pop("live_result", None)

    live_result = st.session_state.get("live_result")
    if live_result:
        score = live_result["probability"]
        decision_threshold = float(metadata.get("decision_threshold", 0.585)) * 100
        signal = "Correction-risk signal" if score >= decision_threshold else "No correction-risk signal"
        c1, c2, c3, c4 = st.columns([1.3, 1, 1, 1.25])
        c1.metric("Estimated correction probability", pct(score))
        c2.metric("Risk category", live_result["band"])
        c3.metric("Model classification", signal)
        c4.metric("Latest market date", pd.Timestamp(live_result["date"]).strftime("%d %b %Y"))
        st.progress(min(max(score / 100, 0.0), 1.0), text=f"Model-estimated correction probability: {score:.2f}%")
        st.caption(f"Binary classification threshold: {decision_threshold:.1f}%. This is separate from the Low/Moderate/High display bands.")
        st.caption("This estimates the model's historical correction label over the next 20 available market observations. It is not a guaranteed or necessarily calibrated probability, and is not investment advice.")
        if live_result["diagnostics"]:
            for note in live_result["diagnostics"]:
                st.warning(note)
        with st.expander("Latest retrieved market observations"):
            st.dataframe(live_result["raw_tail"], use_container_width=True, hide_index=True)
        with st.expander("Features supplied to the model"):
            st.dataframe(live_result["feature_row"], use_container_width=True, hide_index=True)
    else:
        st.info(f"No live estimate has been fetched in this session. The historical dataset currently ends on {latest_date:%d %b %Y}.")

    st.divider()
    st.subheader("Historical reference")
    historical_score = float(model.predict_proba(df.iloc[[-1]][FEATURES])[:, 1][0]) * 100
    c1, c2, c3 = st.columns([1.3, 1, 1])
    c1.metric("Last historical model score", pct(historical_score))
    c2.metric("Historical risk category", risk_band(historical_score))
    c3.metric("Historical observation", latest_date.strftime("%d %b %Y"))
    st.caption("This historical score is retained for reference and is not today's market estimate.")

    st.subheader("Market condition indicators")
    a, b, c = st.columns(3)
    a.metric("NIFTY drawdown from 252-observation peak", f"{latest['drawdown']:.2f}%")
    b.metric("NIFTY 20-observation return", f"{latest['nifty_return_20d']*100:.2f}%")
    c.metric("India VIX 1-observation change", f"{latest['vix_close_change_1d']:.2f}")

    st.subheader("Why did the model assign this score?")
    contributions = explain_lr(model, df.iloc[[-1]])
    if not contributions.empty:
        positive = contributions.nlargest(3, "Contribution").sort_values("Contribution")
        negative = contributions.nsmallest(3, "Contribution").sort_values("Contribution")
        left, right = st.columns(2)
        with left:
            st.markdown("**Factors pushing the model score upward**")
            fig = px.bar(positive, x="Contribution", y="Feature", orientation="h")
            st.plotly_chart(fig, use_container_width=True)
        with right:
            st.markdown("**Factors pushing the model score downward**")
            fig = px.bar(negative, x="Contribution", y="Feature", orientation="h")
            st.plotly_chart(fig, use_container_width=True)
        st.caption("These are Logistic Regression model contributions, not causal explanations.")
    else:
        st.info("Feature-level explanation is unavailable for the loaded model artifact.")

    with st.expander("How to use this dashboard"):
        st.markdown(
            "- **Overview:** Read the historical model score and the indicators behind it.\n"
            "- **Risk Trend:** Explore out-of-sample test-period risk estimates over time.\n"
            "- **Market Health:** Review drawdown, returns, volatility proxies and currency movement.\n"
            "- **Model Insights:** Inspect the final holdout evaluation and model limitations.\n"
            "- **How It Works:** Read the target definition, methodology and caveats."
        )

elif page == "Risk Trend":
    st.subheader("Out-of-sample correction-risk trend")
    st.caption(
        "This chart uses predictions on the untouched chronological test set, "
        "not in-sample predictions from the production model."
    )
    p = predictions.copy()
    p["Risk"] = p["Correction_probability_pct"]
    fig = px.area(p, x="Date", y="Risk", title="Estimated correction probability across the test period")
    fig.add_hline(y=35, line_dash="dot", annotation_text="Moderate band starts (35%)")
    fig.add_hline(y=60, line_dash="dot", annotation_text="High band starts (60%)")
    fig.update_yaxes(title="Model-estimated probability (%)", range=[0, 100])
    st.plotly_chart(fig, use_container_width=True)

    p["Risk category"] = pd.cut(
        p["Correction_probability_pct"], [-0.001, 35, 60, 100.001],
        labels=["Low", "Moderate", "High"]
    )
    counts = p["Risk category"].value_counts().reindex(["Low", "Moderate", "High"]).fillna(0)
    fig = px.bar(x=counts.index, y=counts.values, labels={"x": "Risk category", "y": "Test observations"},
                 title="Test-period observations by displayed risk band")
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("**Historical test-period predictions**")
    st.dataframe(p.tail(20), use_container_width=True, hide_index=True)

elif page == "Market Health":
    st.subheader("Market health indicators")
    st.caption("Historical indicator charts use the frozen model-ready dataset. The live estimate is fetched separately from the Overview page.")
    left, right = st.columns(2)
    with left:
        fig = px.line(df, x="Date", y="drawdown", title="NIFTY drawdown from rolling 252-observation peak")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        fig = px.line(df, x="Date", y="max_drawdown_20d", title="Worst drawdown within trailing 20 observations")
        st.plotly_chart(fig, use_container_width=True)

    left, right = st.columns(2)
    with left:
        ret = df[["Date", "nifty_return_5d", "nifty_return_20d", "nifty_return_60d"]].melt(
            id_vars="Date", var_name="Window", value_name="Return"
        )
        ret["Return"] *= 100
        fig = px.line(ret, x="Date", y="Return", color="Window", title="NIFTY trailing returns")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        fig = px.line(df, x="Date", y="vix_close_pct_change_1d", title="India VIX percentage change (1 observation)")
        st.plotly_chart(fig, use_container_width=True)

    fig = px.line(df, x="Date", y="usdinr_return_5d_lag1", title="USD/INR 5-observation return (1-row lag)")
    st.plotly_chart(fig, use_container_width=True)

    st.info(
        "The model-ready CSV contains engineered indicators rather than raw NIFTY, VIX and USD/INR "
        "closing levels. Therefore this section shows indicator histories, not absolute index/quote snapshots."
    )

elif page == "Model Insights":
    st.subheader("Final chronological holdout performance")
    st.caption("These metrics belong to the evaluation-only model on the untouched test set.")
    cards = st.columns(4)
    cards[0].metric("Precision", f"{metrics['precision']:.1%}")
    cards[1].metric("Recall", f"{metrics['recall']:.1%}")
    cards[2].metric("F1-score", f"{metrics['f1']:.3f}")
    cards[3].metric("PR-AUC", f"{metrics['pr_auc']:.3f}")

    cards2 = st.columns(4)
    cards2[0].metric("Accuracy", f"{metrics['accuracy']:.1%}")
    cards2[1].metric("ROC-AUC", f"{metrics['roc_auc']:.3f}")
    cards2[2].metric("Brier score", f"{metrics['brier_score']:.3f}")
    cards2[3].metric("Test observations", f"{int(metrics['test_rows']):,}")

    st.markdown("**Confusion matrix**")
    cm = np.array([[230, 89], [15, 107]])
    fig = px.imshow(
        cm, text_auto=True, x=["Predicted: No", "Predicted: Yes"],
        y=["Actual: No", "Actual: Yes"], color_continuous_scale="Blues",
        labels={"x": "", "y": "", "color": "Observations"},
        title="Test-set classification outcomes"
    )
    st.plotly_chart(fig, use_container_width=True)
    st.caption("89 false alarms · 15 missed positive cases · 107 correctly identified positive cases.")

    st.subheader("Permutation feature importance")
    imp = importance.sort_values("Importance_mean", ascending=True)
    fig = px.bar(imp, x="Importance_mean", y="Feature", orientation="h",
                 error_x="Importance_std", title="Change in test PR-AUC when a feature is permuted")
    st.plotly_chart(fig, use_container_width=True)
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

elif page == "How It Works":
    st.subheader("What does the model estimate?")
    st.write(
        "For each eligible observation, the model estimates whether NIFTY 50 may close "
        "at least 10% below the reference peak recorded at prediction time within the next "
        "20 available dataset observations."
    )
    st.markdown(
        """
        **Target construction**
        - Reference peak: highest NIFTY 50 close in the current and previous 251 available observations (252-row window).
        - Correction threshold: 90% of that reference peak.
        - Positive label: at least one of the next 20 available observations closes at or below that fixed threshold.
        - Rows already in correction are excluded from the model-ready dataset.
        - The final 20 rows cannot receive a complete forward-looking label.

        **Model inputs**
        - NIFTY returns over 5, 20 and 60 observations.
        - Drawdown from the rolling 252-observation peak.
        - Rows since the most recent peak.
        - Worst drawdown over the trailing 20 observations.
        - India VIX daily absolute and percentage changes.
        - Lagged USD/INR 5-observation return.

        **Evaluation**
        - Five expanding-window time-series folds within the development period.
        - 20-observation gaps to reduce target-horizon overlap.
        - Model selection and threshold selection from pooled out-of-fold predictions.
        - Final chronological test set of 441 observations, 8 July 2024 to 5 November 2026.

        **Important limitations**
        - Probability estimates are not guaranteed to be calibrated.
        - Test precision was moderate; false alarms were more common than missed positive cases.
        - Historical performance may not persist across market regimes.
        - The model is not a trading system and does not provide investment advice.
        """
    )
    st.subheader("Model input definitions")
    definitions = pd.DataFrame([
        ["nifty_return_5d / 20d / 60d", "Close today divided by close k available rows earlier, minus 1."],
        ["drawdown", "Percentage difference between today's close and the rolling 252-row peak."],
        ["days_since_peak", "Available rows since the most recent occurrence of the rolling-window high."],
        ["max_drawdown_20d", "Worst peak-to-trough drawdown within the trailing 20 observations."],
        ["vix_close_change_1d", "India VIX close minus previous available row's close."],
        ["vix_close_pct_change_1d", "India VIX percentage change from previous available row."],
        ["usdinr_return_5d_lag1", "USD/INR 5-row return shifted by one row to address close-timestamp uncertainty."],
    ], columns=["Feature", "Definition"])
    st.dataframe(definitions, use_container_width=True, hide_index=True)

st.divider()
st.caption(
    "Educational research prototype · Live quotes depend on Yahoo Finance availability · Model-estimated probabilities are uncertain · "
    "Not investment advice."
)
