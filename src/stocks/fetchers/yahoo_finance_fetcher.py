import logging
from typing import Optional

import numpy as np
import pandas as pd
import yfinance as yf

log = logging.getLogger(__name__)

# Make period long enough to likely include 50 trading days.
YF_HISTORY_PERIOD: str = "6mo"


def _calc_momentum(hist_close: pd.Series) -> float:
    """Compute a robust momentum proxy: (last - SMA)/SMA with fallbacks.

    Tries 50-day SMA with min_periods, falls back to 20-day SMA if needed.

    Args:
        hist_close: Close-price time series.

    Returns:
        Momentum value as float. Returns 0.0 if insufficient data.
    """
    if hist_close is None or hist_close.empty:
        return 0.0

    sma50 = hist_close.rolling(50, min_periods=20).mean().iloc[-1]
    base = sma50
    if pd.isna(base):
        sma20 = hist_close.rolling(20, min_periods=10).mean().iloc[-1]
        base = sma20

    if pd.isna(base) or base == 0:
        return 0.0

    last = hist_close.iloc[-1]
    if pd.isna(last):
        return 0.0

    return float((last - base) / base)


def fetch_market_data(ticker_index: pd.Index) -> pd.DataFrame:
    """Fetch market features for each ticker using yfinance.

    Features:
      - price: last close
      - momentum: (last - SMA)/SMA with fallbacks
      - avg_volume: mean recent volume (tail 60)
      - mkt_cap: market capitalization (fast_info preferred, fallback to info)

    Args:
        ticker_index: Index of tickers (strings) to fetch.

    Returns:
        DataFrame indexed by ticker with the columns:
            ["price", "momentum", "avg_volume", "mkt_cap"].
        May be empty if no data is available.
    """
    records: list[list[float]] = []

    for ticker in ticker_index:
        try:
            yft = yf.Ticker(ticker)
            hist = yft.history(period=YF_HISTORY_PERIOD, auto_adjust=False)

            if hist.empty or "Close" not in hist or "Volume" not in hist:
                continue

            close = hist["Close"].replace([np.inf, -np.inf], np.nan).dropna()
            vol = hist["Volume"].replace([np.inf, -np.inf], np.nan).dropna()
            if close.empty or vol.empty:
                continue

            last_price = float(close.iloc[-1])
            momentum = _calc_momentum(close)
            avg_volume = float(vol.tail(60).mean())

            # Prefer fast_info for market cap (faster and often more reliable)
            market_cap: Optional[float] = None
            try:
                fi = getattr(yft, "fast_info", None)
                if fi and getattr(fi, "market_cap", None):
                    market_cap = float(fi.market_cap)
            except Exception:
                market_cap = None

            if market_cap is None:
                info = yft.info or {}
                market_cap = float(info.get("marketCap") or 0)

            records.append([ticker, last_price, momentum, avg_volume, market_cap])

        except Exception as e:
            log.error(f"Market data error for {ticker} (ignored): {e}")
            continue

    if not records:
        return pd.DataFrame(columns=["price", "momentum", "avg_volume", "mkt_cap"])

    return pd.DataFrame(
        records, columns=["ticker", "price", "momentum", "avg_volume", "mkt_cap"]
    ).set_index("ticker")
