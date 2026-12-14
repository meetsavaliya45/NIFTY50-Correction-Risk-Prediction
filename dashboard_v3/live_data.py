from __future__ import annotations

from datetime import datetime, time
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

FEATURES = [
    "nifty_return_5d", "nifty_return_20d", "nifty_return_60d",
    "drawdown", "days_since_peak", "max_drawdown_20d",
    "vix_close_change_1d", "vix_close_pct_change_1d",
    "usdinr_return_5d_lag1",
]

# These constants are shared by the live feature builder and the dashboard's
# historical reference-peak chart. They match the frozen target specification.
REFERENCE_WINDOW = 252
CORRECTION_FRACTION = 0.90
PREDICTION_HORIZON = 20

MARKET_TZ = ZoneInfo("Asia/Kolkata")
# NSE's regular equity session ends at 15:30 IST and its closing session runs
# through 16:00 IST. Keep a 15-minute buffer before accepting today's daily bar.
SESSION_FINALIZATION_TIME = time(16, 15)


def _now_ist(now_ist: datetime | None = None) -> datetime:
    """Return an aware IST datetime; naive test inputs are interpreted as IST."""
    if now_ist is None:
        return datetime.now(MARKET_TZ)
    if now_ist.tzinfo is None:
        return now_ist.replace(tzinfo=MARKET_TZ)
    return now_ist.astimezone(MARKET_TZ)


def filter_unfinished_current_session(
    nifty: pd.DataFrame,
    now_ist: datetime | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Exclude a same-day daily candle until the NSE session/closing buffer has passed.

    Weekend-dated observations are held until the following calendar day. This is
    deliberately conservative for special Saturday/Sunday sessions whose hours
    may differ from the normal weekday schedule.
    """
    frame = nifty.copy()
    if frame.empty or "date" not in frame.columns:
        return frame, []

    now = _now_ist(now_ist)
    today = pd.Timestamp(now.date())
    dates = pd.to_datetime(frame["date"], errors="coerce").dt.normalize()
    has_today = bool((dates == today).any())
    if not has_today:
        return frame, []

    is_weekend = now.weekday() >= 5
    before_finalization = now.time().replace(tzinfo=None) < SESSION_FINALIZATION_TIME
    if is_weekend or before_finalization:
        frame = frame.loc[dates < today].copy().reset_index(drop=True)
        if is_weekend:
            message = (
                "A market-data row dated today was held back. Weekend and special-session "
                "hours can differ from the normal NSE schedule, so it will be eligible "
                "for scoring from the next calendar day."
            )
        else:
            message = (
                "The current day's NIFTY candle was excluded because the normal NSE "
                "equity session and closing window have not passed the 16:15 IST safety "
                "cut-off. The estimate uses the latest earlier completed session."
            )
        return frame, [message]

    return frame, []


def calculate_reference_levels(close: pd.Series) -> pd.DataFrame:
    """Calculate the model's rolling reference peak and its 90% correction line.

    At each observation t, the reference peak is the maximum close across t-251
    through t (252 available observations, including t). The threshold is fixed
    at 90% of that peak for evaluating the following 20 observations.
    """
    c = pd.to_numeric(close, errors="coerce")
    peak = c.rolling(REFERENCE_WINDOW, min_periods=1).max()
    threshold = peak * CORRECTION_FRACTION
    drawdown = (c / peak - 1) * 100
    in_correction = (c <= threshold).astype("Int64")
    return pd.DataFrame(
        {
            "reference_peak": peak,
            "correction_threshold_price": threshold,
            "drawdown": drawdown,
            "in_correction_now": in_correction,
        },
        index=close.index,
    )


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
    """Reproduce the frozen training features on chronological market rows."""
    d = raw.copy().sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)
    for col in ["nifty50_close", "india_vix_close", "usd_inr_close"]:
        d[col] = pd.to_numeric(d[col], errors="coerce")

    close = d["nifty50_close"]
    for k in (5, 20, 60):
        d[f"nifty_return_{k}d"] = close / close.shift(k) - 1

    levels = calculate_reference_levels(close)
    for col in levels.columns:
        d[col] = levels[col]

    # Distance in available rows to the most recent occurrence of the rolling maximum.
    vals = close.to_numpy(dtype=float)
    days_since_peak = np.full(len(d), np.nan)
    for i in range(len(d)):
        window = vals[max(0, i - REFERENCE_WINDOW + 1): i + 1]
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


def fetch_latest_market_data(max_staleness_days: int = 5, now_ist: datetime | None = None):
    """Fetch daily quotes, exclude unfinished current-day bars, and build latest features."""
    now = _now_ist(now_ist)
    nifty = _download("^NSEI", period="3y")
    vix = _download("^INDIAVIX", period="3y")
    fx = _download("USDINR=X", period="3y")

    if nifty.empty or not {"Open", "High", "Low", "Close"}.issubset(nifty.columns):
        raise RuntimeError("Yahoo Finance did not return usable NIFTY 50 OHLC data.")
    if vix.empty or "Close" not in vix.columns:
        raise RuntimeError("Yahoo Finance did not return usable India VIX closing data.")

    nifty, diagnostics = filter_unfinished_current_session(nifty, now)
    if nifty.empty:
        raise RuntimeError(
            "No completed NIFTY 50 daily candle is available after excluding today's unfinished session. "
            "Please retry after the market-data provider publishes a completed daily bar."
        )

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
    if len(out) < REFERENCE_WINDOW + 1:
        raise RuntimeError(
            f"Only {len(out)} NIFTY observations retrieved; at least {REFERENCE_WINDOW + 1} "
            "are required for the rolling reference-peak feature and return calculations."
        )

    latest_date = pd.Timestamp(out["date"].iloc[-1]).normalize()
    age = (pd.Timestamp(now.date()) - latest_date).days
    if age > max_staleness_days:
        raise RuntimeError(
            f"Latest completed NIFTY observation is {latest_date:%d %b %Y}, {age} calendar days old. "
            "Refusing to show a stale live estimate."
        )
    if pd.isna(out["india_vix_close"].iloc[-1]):
        raise RuntimeError("India VIX is missing for the latest NIFTY session. Refusing to score mismatched market dates.")

    features = calculate_live_features(out)
    latest = features.iloc[[-1]][FEATURES].copy()
    required_now = [c for c in FEATURES if c != "usdinr_return_5d_lag1"]
    missing_required = [c for c in required_now if pd.isna(latest.iloc[0][c])]
    if missing_required:
        raise RuntimeError("Required live features are missing: " + ", ".join(missing_required))

    if pd.isna(latest.iloc[0]["usdinr_return_5d_lag1"]):
        diagnostics.append(
            "USD/INR lagged return is unavailable; the saved training pipeline will apply its fitted median imputation."
        )
    return out, features, latest, diagnostics
