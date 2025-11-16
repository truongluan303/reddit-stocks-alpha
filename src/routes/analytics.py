import pandas as pd
from flask import jsonify
from flask import request

from . import app_routes
from src.stocks.analyzer import get_stock_analysis


@app_routes.route("/api/analytics", methods=["POST"])
def api_analyze():
    # Accept JSON only
    data = request.get_json(silent=True) or {}
    tickers_raw = data.get("tickers", "")
    lookback_raw = data.get("lookback_hours", 24)

    # Parse tickers from string or list
    if isinstance(tickers_raw, list):
        tickers = [str(t).strip().upper() for t in tickers_raw if str(t).strip()]
    else:
        parts = str(tickers_raw).replace(" ", ",").split(",")
        tickers = [p.strip().upper() for p in parts if p.strip()]

    # Validate lookback
    try:
        lookback_hours = int(lookback_raw)
        if lookback_hours < 1 or lookback_hours > 168:
            raise ValueError
    except Exception:
        return (
            jsonify({"error": "lookback_hours must be an integer between 1 and 1440"}),
            400,
        )

    if not tickers:
        return jsonify({"error": "Please provide at least one ticker."}), 400

    # Run analysis
    try:
        df = get_stock_analysis(tickers=tickers, lookback_hours=lookback_hours)
    except Exception:
        # hide internals; log e in real deployments
        return jsonify({"error": "Analysis failed."}), 500

    if df is None or (isinstance(df, pd.DataFrame) and df.empty):
        return jsonify({"error": "No results for the given inputs."}), 404

    # Reset index so 'ticker' becomes a column
    try:
        df_reset = df.reset_index(names="ticker")  # pandas >= 2.0
    except TypeError:
        df_reset = df.reset_index().rename(columns={"index": "ticker"})

    # Preserve numeric types (ints stay ints if possible)
    # Convert possible float "integers" to int for the known count columns
    for c in ("mentions", "positive", "neutral", "negative"):
        if c in df_reset.columns:
            try:
                df_reset[c] = df_reset[c].astype("int64")
            except Exception:
                pass

    columns = [c for c in df_reset.columns if c != "ticker"]
    rows = df_reset.to_dict(orient="records")

    return (
        jsonify(
            {
                "tickers": tickers,
                "lookback_hours": lookback_hours,
                "columns": columns,
                "rows": rows,
            }
        ),
        200,
    )
