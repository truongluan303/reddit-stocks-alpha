import logging

import numpy as np
import pandas as pd

from src.stocks.fetchers import reddit_fetcher as reddit
from src.stocks.fetchers import yahoo_finance_fetcher as yahoofinance

log = logging.getLogger(__name__)

# Final scoring weights (sum to 1.0)
WEIGHTS: dict[str, float] = {
    "mentions": 0.35,
    "sentiment": 0.25,  # continuous FinBERT score: P(pos) - P(neg)
    "momentum": 0.20,
    "liquidity": 0.20,
}


def _zscore_safe(series: pd.Series) -> pd.Series:
    """Return a variance-safe Z-score (0 where variance ~ 0 or values are NaN).

    Args:
        series: Numeric pandas Series.

    Returns:
        Z-scored series aligned to input index, NaN-safe.
    """
    if series.isna().all():
        return pd.Series(0.0, index=series.index)
    mean = series.mean()
    std = series.std(ddof=0)
    if std == 0 or np.isclose(std, 0.0):
        return pd.Series(0.0, index=series.index)
    return ((series - mean) / std).fillna(0.0)


def get_stock_analysis(tickers: list[str], lookback_hours: int) -> pd.DataFrame:
    df_mentions = reddit.collect_mentions(tickers, lookback_hours=lookback_hours)

    if df_mentions.empty:
        log.warning("No Reddit mentions found in the lookback window.")
        return

    # Aggregate Reddit features:
    #  - mentions (count)
    #  - sentiment (mean of continuous FinBERT score)
    #  - label counts (positive/neutral/negative)
    buzz = df_mentions.groupby("ticker").size().rename("mentions")
    mean_score = df_mentions.groupby("ticker")["score"].mean().rename("sentiment")
    label_counts = (
        pd.crosstab(df_mentions["ticker"], df_mentions["label"])
        .reindex(buzz.index, fill_value=0)
        .rename(columns=str)
    )

    reddit_data = pd.concat([buzz, mean_score, label_counts], axis=1).fillna(0.0)
    log.info(f"Aggregated Reddit data for {reddit_data.shape[0]} tickers.")

    # Market features
    market_data = yahoofinance.fetch_market_data(reddit_data.index)
    if market_data.empty:
        log.warning("Market data unavailable for mentioned tickers.")
        return

    # Merge and keep rows with complete market data
    full = reddit_data.join(market_data, how="left").dropna(
        subset=["price", "momentum", "avg_volume", "mkt_cap"]
    )

    if full.empty:
        log.warning("No overlap between Reddit mentions and valid market data.")
        return

    # Normalize numeric features (variance-safe)
    full["mentions_z"] = _zscore_safe(full["mentions"].astype(float))
    full["sentiment_z"] = _zscore_safe(full["sentiment"].astype(float))
    full["momentum_z"] = _zscore_safe(full["momentum"].astype(float))

    # Liquidity: median cut on both market cap and volume
    mkt_cap_cut = full["mkt_cap"].quantile(0.5) if full["mkt_cap"].notna().any() else 0
    vol_cut = (
        full["avg_volume"].quantile(0.5) if full["avg_volume"].notna().any() else 0
    )
    full["liquidity"] = np.where(
        (full["mkt_cap"] >= mkt_cap_cut) & (full["avg_volume"] >= vol_cut), 1, 0
    )

    # Final score
    full["AlphaScore"] = (
        WEIGHTS["mentions"] * full["mentions_z"]
        + WEIGHTS["sentiment"] * full["sentiment_z"]
        + WEIGHTS["momentum"] * full["momentum_z"]
        + WEIGHTS["liquidity"] * full["liquidity"]
    )

    # Display
    cols_pref = [
        "mentions",
        "positive",
        "neutral",
        "negative",
        "sentiment",
        "momentum",
        "AlphaScore",
    ]
    cols_show = [c for c in cols_pref if c in full.columns]
    out = full.sort_values("AlphaScore", ascending=False).loc[:, cols_show]

    return out
