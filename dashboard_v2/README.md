NIFTY 50 Correction Risk Dashboard v2
# NIFTY 50 Correction Radar — Dashboard v2

Streamlit dashboard using the finalized Logistic Regression model and a separate on-demand daily market-data scoring pipeline.

## Run locally
```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Live market estimate
On the Overview page, select **Fetch latest market data & predict**. The app retrieves recent daily NIFTY 50 (`^NSEI`), India VIX (`^INDIAVIX`) and USD/INR (`USDINR=X`) observations through Yahoo Finance, calculates the same nine features used by the finalized model, and scores the latest available NIFTY session with the saved Logistic Regression pipeline.

The live estimate is on demand, not exchange-grade real-time data or a background scheduled refresh. Quotes may be delayed, incomplete, revised or unavailable. The app refuses to score when the latest NIFTY observation is stale or the latest India VIX observation is missing. If the lagged USD/INR feature is unavailable, the saved pipeline's fitted imputer handles it and the app displays a warning.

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
The displayed score is a model-estimated probability for the historical target definition (a qualifying correction within the next 20 available market observations). It is not guaranteed to be calibrated, is not a guarantee of a market event, and is not investment advice. Yahoo Finance is a convenience data source, not an exchange-grade feed.
