# NIFTY 50 Correction Radar — Dashboard v2 (dark pink redesign)

Streamlit dashboard using the finalized Logistic Regression model and a daily market-data scoring pipeline.

## Run locally
```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Live market estimate
On the Overview page, use **Refresh data** to fetch a fresh estimate. The app retrieves recent daily NIFTY 50 (`^NSEI`), India VIX (`^INDIAVIX`) and USD/INR (`USDINR=X`) observations through Yahoo Finance, calculates the same nine features used by the finalized model, and scores the latest available NIFTY session with the saved Logistic Regression pipeline.

The live estimate is refreshed on app open and on demand with **Refresh data**; it is not an exchange-grade real-time feed or a background scheduled refresh. Quotes may be delayed, revised or unavailable. To avoid scoring on an unfinished daily candle, the app excludes a same-day NIFTY row before **16:15 IST** (a buffer after NSE's normal equity closing window). A weekend-dated row is held until the next calendar day because special-session hours can differ. The app also refuses to score when the latest completed NIFTY observation is stale or the latest India VIX observation is missing. If the lagged USD/INR feature is unavailable, the saved pipeline's fitted imputer handles it and the app displays a warning.

## Files
- `app.py`: Streamlit dashboard and live scoring display
- `live_data.py`: market-data retrieval, validation and exact nine-feature calculations
- `data/nifty50_final_model_ready.csv`: frozen historical model-ready data
- `data/test_set_predictions.csv`: untouched chronological holdout predictions
- `data/final_test_metrics.csv`: final holdout metrics
- `data/permutation_feature_importance.csv`: held-out permutation importance
- `models/nifty50_correction_model.joblib`: production Logistic Regression pipeline
- `models/model_metadata.json`: model configuration and data end date

## Important evaluation note
The Risk Trend tab continues to use the untouched out-of-sample test predictions. Do not replace these with retrospective predictions from the production model trained on all observations. Fetching live data does not retrain or alter the saved model or its historical evaluation.

## Limitations
The target is defined at prediction observation t as follows: the reference peak is the highest NIFTY 50 close from t-251 through t (252 available observations, including t); the threshold is 90% of that peak and is fixed at t for the next 20 available observations. A positive label requires the current close to be above that threshold and at least one of the next 20 closes to reach or fall below it. Observations already at/below the threshold are excluded from this correction-onset model's model-ready data. The dashboard's historical price chart uses the same rolling 252-observation peak and its 90% threshold.

The displayed score is a model-estimated probability and is not guaranteed to be calibrated, is not a guarantee of a market event, and is not investment advice. Yahoo Finance is a convenience data source, not an exchange-grade feed. The 16:15 IST safeguard follows the normal NSE schedule and is intentionally conservative; exceptional weekday special-session schedules may require an additional calendar-aware control.


## Redesign notes (UI only)
The model, nine predictive features, risk bands (Low <35, Moderate 35-<60, High >=60), decision threshold and evaluation data are unchanged. Live-data session handling and shared reference-peak calculations were tightened.

- `.streamlit/config.toml`: dark theme (near-black + pink).
- `ui_helpers.py` (new): colours, CSS, HTML cards, market-state / health-indicator rules, band-reliability table, what-if scorer. Pure Python, unit-tested.
- `app.py`: top tabs (Overview, Risk Trend, Market Health, What-If, Model Insights, How It Works) replace the sidebar radio.
- Live data now loads automatically when the app opens (same `fetch_latest_market_data()`; results cached 10 minutes; **Refresh data** bypasses the cache).
  Set `AUTO_FETCH_ON_OPEN = False` at the top of `app.py` to return to click-to-fetch.
- Score-driver chart now explains the *live* score (it previously explained the stored 5 Nov row).
- New: "already in correction" banner when NIFTY is at or below 90% of its rolling 252-observation reference peak (the model targets correction onset).
- New: band-reliability cards on Risk Trend, What-If tab, plain-language health cards.

## Tests
```bash
python tests/test_helpers.py           # logic tests for ui_helpers
python tests/run_app_with_stubs.py     # runs app.py with stand-ins for streamlit/plotly on simulated data
streamlit run app.py                   # still do a real visual check
```
