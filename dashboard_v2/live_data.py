from __future__ import annotations

import warnings
from datetime import datetime

import numpy as np
import pandas as pd

FEATURES = [
    "nifty_return_5d", "nifty_return_20d", "nifty_return_60d",
    "drawdown", "days_since_peak", "max_drawdown_20d",
    "vix_close_change_1d", "vix_close_pct_change_1d",
    "usdinr_return_5d_lag1",
]


def _download(ticker: str, period: str = "3y") -> pd.DataFrame:
    try:
        import yfinance as yf
    except ImportError as exc:
        raise RuntimeError("yfinance is not installed. Install the dashboard requirements first.") from exc
    frame = yf.download(
        ticker, period=period, interval="1d", auto_adjust=False,
        progress=False, threads=False
    )
    if frame is None or frame.empty:
        return pd.DataFrame()
    if isinstance(frame.columns, pd.MultiIndex):
        frame.columns = frame.columns.get_level_values(0)
    frame = frame.reset_index()
    date_col = "Date" if "Date" in frame.columns else frame.columns[0]
    frame = frame.rename(columns={date_col: "date"})
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce", utc=True).dt.tz_convert(None).dt.normalize()
    return frame.dropna(subset=["date"]).sort_values("date").drop_duplicates("date", keep="last")


def calculate_live_features(raw: pd.DataFrame) -> pd.DataFrame:
    """Reproduce the frozen training feature definitions on chronological market rows."""
    d = raw.copy().sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)
    for col in ["nifty50_close", "india_vix_close", "usd_inr_close"]:
        d[col] = pd.to_numeric(d[col], errors="coerce")

    close = d["nifty50_close"]
    for k in (5, 20, 60):
        d[f"nifty_return_{k}d"] = close / close.shift(k) - 1

    # Same as training: rolling 252 observations, including the current observation.
    peak = close.rolling(252, min_periods=1).max()
    d["drawdown"] = (close / peak - 1) * 100

    # Distance in available rows to the most recent occurrence of the rolling maximum.
    vals = close.to_numpy(dtype=float)
    days_since_peak = np.full(len(d), np.nan)
    for i in range(len(d)):
        window = vals[max(0, i - 251): i + 1]
        if np.isfinite(window).all():
            days_since_peak[i] = int(np.argmax(window[::-1]))
    d["days_since_peak"] = days_since_peak

    # Trailing 20 observations only; running maximum is reset at the start of each window.
    def trailing_max_drawdown(window: np.ndarray) -> float:
        if not np.isfinite(window).all():
            return np.nan
        running_peak = np.maximum.accumulate(window)
        return float(np.min((window / running_peak - 1) * 100))

    d["max_drawdown_20d"] = close.rolling(20, min_periods=1).apply(
        trailing_max_drawdown, raw=True
    )

    vix = d["india_vix_close"]
    d["vix_close_change_1d"] = vix.diff()
    d["vix_close_pct_change_1d"] = vix.pct_change(fill_method=None) * 100

    fx = d["usd_inr_close"]
    # Exact training definition: FX close at t-1 divided by close at t-6, minus one.
    d["usdinr_return_5d_lag1"] = fx.shift(1) / fx.shift(6) - 1
    return d


def fetch_latest_market_data(max_staleness_days: int = 5):
    """Fetch recent daily quotes and return validated raw data + latest feature row."""
    nifty = _download("^NSEI", period="3y")
    vix = _download("^INDIAVIX", period="3y")
    fx = _download("USDINR=X", period="3y")

    if nifty.empty or not {"Open", "High", "Low", "Close"}.issubset(nifty.columns):
        raise RuntimeError("Yahoo Finance did not return usable NIFTY 50 OHLC data.")
    if vix.empty or "Close" not in vix.columns:
        raise RuntimeError("Yahoo Finance did not return usable India VIX closing data.")

    out = nifty[["date", "Open", "High", "Low", "Close"]].rename(columns={
        "Open": "nifty50_open", "High": "nifty50_high",
        "Low": "nifty50_low", "Close": "nifty50_close",
    })
    out = out.merge(vix[["date", "Close"]].rename(columns={"Close": "india_vix_close"}), on="date", how="left")
    if not fx.empty and "Close" in fx.columns:
        out = out.merge(fx[["date", "Close"]].rename(columns={"Close": "usd_inr_close"}), on="date", how="left")
    else:
        out["usd_inr_close"] = np.nan

    out = out.sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)
    out = out.dropna(subset=["nifty50_close"])
    if len(out) < 253:
        raise RuntimeError(f"Only {len(out)} NIFTY observations retrieved; at least 253 are required for the 252-observation peak feature.")

    latest_date = pd.Timestamp(out["date"].iloc[-1]).normalize()
    age = (pd.Timestamp(datetime.utcnow().date()) - latest_date).days
    if age > max_staleness_days:
        raise RuntimeError(f"Latest NIFTY observation is {latest_date:%d %b %Y}, {age} days old. Refusing to show a stale live estimate.")
    if pd.isna(out["india_vix_close"].iloc[-1]):
        raise RuntimeError("India VIX is missing for the latest NIFTY session. Refusing to score mismatched market dates.")

    features = calculate_live_features(out)
    latest = features.iloc[[-1]][FEATURES].copy()
    required_now = [c for c in FEATURES if c != "usdinr_return_5d_lag1"]
    missing_required = [c for c in required_now if pd.isna(latest.iloc[0][c])]
    if missing_required:
        raise RuntimeError("Required live features are missing: " + ", ".join(missing_required))

    diagnostics = []
    if pd.isna(latest.iloc[0]["usdinr_return_5d_lag1"]):
        diagnostics.append("USD/INR lagged return is unavailable; the saved training pipeline will apply its fitted median imputation.")
    return out, features, latest, diagnostics
