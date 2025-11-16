import logging
import re
import time
from dataclasses import dataclass
from datetime import datetime
from datetime import timedelta

import numpy as np
import pandas as pd
import praw
import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification
from transformers import AutoTokenizer

from src.config import REDDIT_CLIENT_ID
from src.config import REDDIT_CLIENT_SECRET
from src.config import REDDIT_USER_AGENT

log = logging.getLogger(__name__)

reddit = praw.Reddit(
    client_id=REDDIT_CLIENT_ID,
    client_secret=REDDIT_CLIENT_SECRET,
    user_agent=REDDIT_USER_AGENT,
)

default_subreddits = ["stocks", "investing", "wallstreetbets"]


@dataclass
class Mention:
    """Container for a single ticker mention and its FinBERT sentiment."""

    ticker: str
    score: float  # continuous in [-1, 1], defined as P(pos) - P(neg)
    label: str  # one of {"positive", "neutral", "negative"}


def _extract_ticker_mentions(text: str, tickers: list[str]) -> set[str]:
    """Return the set of tickers matched in text.

    Matches both TICKER and $TICKER forms using precompiled regex patterns.

    Args:
        text: Arbitrary Reddit text content (title, selftext, or comment).

    Returns:
        A set of matched ticker symbols (uppercase).
    """
    if not text:
        return set()

    # Compile robust ticker patterns: match "AAPL" or "$AAPL" with word boundaries, case-insensitive.
    TICKER_PATTERNS: dict[str, re.Pattern] = {
        t: re.compile(rf"\b\$?{re.escape(t)}\b", re.IGNORECASE) for t in tickers
    }

    found: set[str] = set()
    for t, pat in TICKER_PATTERNS.items():
        if pat.search(text):
            found.add(t)
    return found


# FinBERT (finance-tuned) model & tokenizer
FINBERT_MODEL: str = "ProsusAI/finbert"  # FinBERT model checkpoint
_tokenizer = AutoTokenizer.from_pretrained(FINBERT_MODEL)
_model = AutoModelForSequenceClassification.from_pretrained(FINBERT_MODEL)
_model.eval()
_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_model.to(_device)


def _finbert_classify(text: str) -> tuple[float, str]:
    """Classify finance sentiment with FinBERT and return a continuous score and label.

    Score is `P(positive) - P(negative)` in [-1, 1].
    Label is argmax of {negative, neutral, positive}.

    Args:
        text: Text to classify (will be truncated to FinBERT's max length).

    Returns:
        (score, label) where score is float in [-1, 1] and label is str.
    """
    if not text or not text.strip():
        return 0.0, "neutral"

    inputs = _tokenizer(
        text.strip(),
        truncation=True,
        max_length=256,
        padding=False,
        return_tensors="pt",
    )
    inputs = {k: v.to(_device) for k, v in inputs.items()}

    with torch.no_grad():
        logits = _model(**inputs).logits
        probs = F.softmax(logits, dim=-1).squeeze(0).cpu().numpy()

    # FinBERT class order: [negative, neutral, positive]
    p_neg, p_neu, p_pos = float(probs[0]), float(probs[1]), float(probs[2])
    score = p_pos - p_neg
    label_idx = int(np.argmax(probs))
    label = ["negative", "neutral", "positive"][label_idx]
    return score, label


def collect_mentions(
    tickers: list[str],
    subreddits: list[str] = default_subreddits,
    limit: int = 300,
    lookback_hours: int = 48,
    comments_limit_per_post: int = 50,
) -> pd.DataFrame:
    """Collect ticker mentions and FinBERT sentiment from Reddit posts (and optional comments).

    Iterates over recent posts in each configured subreddit, filters by the UTC
    lookback window, and records one Mention per (ticker, text).

    When SCAN_COMMENTS is True, scans a capped number of top-level comments on
    posts that already matched a ticker (to control API usage).

    Returns:
        DataFrame with columns ["ticker", "score", "label"].
    """
    mentions: list[Mention] = []
    START_TIME = datetime.utcnow() - timedelta(hours=lookback_hours)

    for sub in subreddits:
        subreddit = reddit.subreddit(sub)

        for post in subreddit.new(limit=limit):
            created = datetime.utcfromtimestamp(post.created_utc)
            if created < START_TIME:
                continue

            body = post.selftext or ""
            post_text = f"{post.title}\n{body}"

            tickers_in_post = _extract_ticker_mentions(post_text, tickers)
            if tickers_in_post:
                score, label = _finbert_classify(post_text)
                for t in tickers_in_post:
                    mentions.append(Mention(t, score, label))

            if tickers_in_post:
                # Only inspect comments if the post is already relevant.
                try:
                    post.comments.replace_more(limit=0)
                    for i, c in enumerate(post.comments[:comments_limit_per_post]):
                        if (
                            c.created_utc
                            and datetime.utcfromtimestamp(c.created_utc) < START_TIME
                        ):
                            continue
                        tx = c.body or ""
                        tickers_in_comment = _extract_ticker_mentions(tx, tickers)
                        if tickers_in_comment:
                            score, label = _finbert_classify(tx)
                            for t in tickers_in_comment:
                                mentions.append(Mention(t, score, label))

                        # Gentle throttle to be kind to API
                        if i % 20 == 19:
                            time.sleep(0.2)
                except Exception as e:
                    log.error("Comment fetch error (ignored):", e)

    if not mentions:
        return pd.DataFrame(columns=["ticker", "score", "label"])

    return pd.DataFrame([m.__dict__ for m in mentions])
