"""Indian power sector & grid events news ingestion and scoring."""

from __future__ import annotations

import argparse
import json
import os
from datetime import date, timedelta
from pathlib import Path

import feedparser
import pandas as pd
import requests

from src.utils.config import NEWS_SIGNALS_PARQUET, ensure_data_dirs

RSS_FEEDS: tuple[str, ...] = (
    "https://energy.economictimes.indiatimes.com/rss/power",
    "https://www.mercomindia.com/feed",
)

GDELT_DOC_URL = "https://api.gdeltproject.org/api/v2/doc/doc"

# Keywords mapped to price/supply impact polarity:
# Positive score => upward MCP pressure (supply tightness / demand surge)
# Negative score => downward MCP pressure (surplus / mild demand / renewable surge)
_BULLISH_PRICE_KEYWORDS: dict[str, float] = {
    "coal shortage": 0.8,
    "heatwave": 0.75,
    "heat wave": 0.75,
    "peak demand": 0.65,
    "power demand": 0.45,
    "supply crunch": 0.85,
    "outage": 0.7,
    "shortfall": 0.7,
    "blackout": 0.8,
    "load shedding": 0.85,
    "high price": 0.5,
    "cerc": 0.25,
    "iex": 0.2,
    "thermal": 0.25,
}

_BEARISH_PRICE_KEYWORDS: dict[str, float] = {
    "monsoon": -0.45,
    "surplus": -0.65,
    "oversupply": -0.7,
    "solar surge": -0.4,
    "renewable addition": -0.35,
    "demand drop": -0.6,
    "mild weather": -0.4,
    "coal stock high": -0.5,
    "price drop": -0.5,
}

_SUPPLY_RISK_TERMS: tuple[str, ...] = (
    "coal shortage",
    "outage",
    "shortfall",
    "supply crunch",
    "load shedding",
    "blackout",
    "heatwave",
    "heat wave",
)


def fetch_rss_articles(feeds: tuple[str, ...] = RSS_FEEDS, timeout: int = 15) -> list[dict]:
    """Fetch recent Indian power-sector articles from RSS feeds."""
    articles: list[dict] = []
    for url in feeds:
        try:
            resp = requests.get(url, timeout=timeout, headers={"User-Agent": "IEX-Forecaster/1.0"})
            resp.raise_for_status()
            parsed = feedparser.parse(resp.content)
            for entry in parsed.entries:
                published = entry.get("published") or entry.get("updated") or ""
                dt = pd.to_datetime(published, errors="coerce", utc=True)
                if pd.isna(dt):
                    dt_date = date.today()
                else:
                    dt_date = dt.tz_convert("Asia/Kolkata").date()
                articles.append(
                    {
                        "date": dt_date,
                        "title": str(entry.get("title", "")).strip(),
                        "summary": str(entry.get("summary", "")).strip(),
                        "source": url,
                    }
                )
        except Exception:
            continue
    return articles


def fetch_gdelt_articles(
    start_date: str,
    end_date: str,
    max_records: int = 100,
    timeout: int = 20,
) -> list[dict]:
    """Query GDELT Doc 2.0 API for historical Indian power/grid articles."""
    start_fmt = pd.Timestamp(start_date).strftime("%Y%m%d000000")
    end_fmt = pd.Timestamp(end_date).strftime("%Y%m%d235959")
    params = {
        "query": '(India OR IEX OR CERC) AND ("power demand" OR "coal shortage" OR heatwave OR electricity OR grid)',
        "mode": "ArtList",
        "format": "json",
        "maxrecords": max_records,
        "startdatetime": start_fmt,
        "enddatetime": end_fmt,
    }
    try:
        resp = requests.get(GDELT_DOC_URL, params=params, timeout=timeout)
        resp.raise_for_status()
        payload = resp.json()
    except Exception:
        return []

    articles: list[dict] = []
    for item in payload.get("articles", []):
        seendate = item.get("seendate", "")
        dt = pd.to_datetime(seendate, format="%Y%m%dT%H%M%SZ", errors="coerce", utc=True)
        if pd.isna(dt):
            continue
        articles.append(
            {
                "date": dt.tz_convert("Asia/Kolkata").date(),
                "title": str(item.get("title", "")).strip(),
                "summary": "",
                "source": str(item.get("domain", "gdelt")),
            }
        )
    return articles


def score_text_deterministic(text: str) -> tuple[float, int]:
    """Score headline/summary text into (sentiment_score in [-1, 1], supply_risk_flag in {0, 1})."""
    lowered = text.lower()
    score = 0.0
    for term, weight in _BULLISH_PRICE_KEYWORDS.items():
        if term in lowered:
            score += weight
    for term, weight in _BEARISH_PRICE_KEYWORDS.items():
        if term in lowered:
            score += weight

    clipped = float(max(-1.0, min(1.0, score)))
    risk_flag = int(any(term in lowered for term in _SUPPLY_RISK_TERMS))
    return round(clipped, 4), risk_flag


def _score_day_with_groq(headlines: list[str], api_key: str) -> dict | None:
    """Optional Groq Llama 3.3 batch scorer for daily power headlines."""
    prompt = (
        "Score these Indian electricity market headlines for Day-Ahead Market price pressure.\n"
        "Return strict JSON with keys: sentiment_score (float -1 to +1, +1 = supply crunch/high price), "
        "supply_risk_flag (0 or 1), headline_summary (1 concise sentence).\n\n"
        + "\n".join(f"- {h}" for h in headlines[:10])
    )
    try:
        resp = requests.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": "llama-3.3-70b-versatile",
                "messages": [{"role": "user", "content": prompt}],
                "response_format": {"type": "json_object"},
                "temperature": 0.1,
            },
            timeout=20,
        )
        resp.raise_for_status()
        content = resp.json()["choices"][0]["message"]["content"]
        return json.loads(content)
    except Exception:
        return None


def aggregate_daily_news(
    articles: list[dict],
    start_date: str,
    end_date: str,
    use_llm: bool = False,
) -> pd.DataFrame:
    """Aggregate scored articles across a complete daily date spine."""
    date_spine = pd.date_range(start_date, end_date, freq="D").date
    groq_key = os.getenv("GROQ_API_KEY", "").strip()

    grouped: dict[date, list[dict]] = {}
    for art in articles:
        grouped.setdefault(art["date"], []).append(art)

    rows: list[dict] = []
    for d in date_spine:
        day_arts = grouped.get(d, [])
        if not day_arts:
            rows.append(
                {
                    "date": pd.Timestamp(d),
                    "sentiment_score": 0.0,
                    "supply_risk_flag": 0,
                    "article_count": 0,
                    "headline_summary": "No major grid or power-supply alerts reported.",
                }
            )
            continue

        headlines = [a["title"] for a in day_arts if a.get("title")]
        llm_result = _score_day_with_groq(headlines, groq_key) if (use_llm and groq_key and headlines) else None

        if llm_result and "sentiment_score" in llm_result:
            sentiment = float(max(-1.0, min(1.0, float(llm_result["sentiment_score"]))))
            risk_flag = int(bool(llm_result.get("supply_risk_flag", 0)))
            summary = str(llm_result.get("headline_summary", headlines[0]))
        else:
            scores, flags = zip(
                *(score_text_deterministic(f"{a.get('title', '')} {a.get('summary', '')}") for a in day_arts)
            )
            sentiment = round(float(sum(scores) / len(scores)), 4)
            risk_flag = int(max(flags))
            summary = "; ".join(headlines[:2]) if headlines else "Power market news recorded."

        rows.append(
            {
                "date": pd.Timestamp(d),
                "sentiment_score": sentiment,
                "supply_risk_flag": risk_flag,
                "article_count": len(day_arts),
                "headline_summary": summary,
            }
        )

    return pd.DataFrame(rows)


def fetch_news_signals(
    start_date: str,
    end_date: str,
    use_llm: bool = False,
    output_parquet: Path = NEWS_SIGNALS_PARQUET,
) -> pd.DataFrame:
    """Fetch GDELT + RSS articles and save daily structured grid-event signals."""
    ensure_data_dirs()
    articles = fetch_gdelt_articles(start_date=start_date, end_date=end_date)
    articles.extend(fetch_rss_articles())

    df = aggregate_daily_news(
        articles=articles,
        start_date=start_date,
        end_date=end_date,
        use_llm=use_llm,
    )
    df.to_parquet(output_parquet, index=False)
    return df


def main() -> None:
    default_end = date.today() - timedelta(days=5)
    default_start = default_end - timedelta(days=89)

    parser = argparse.ArgumentParser(description="Fetch and score Indian power-grid news.")
    parser.add_argument("--start-date", type=str, default=default_start.isoformat())
    parser.add_argument("--end-date", type=str, default=default_end.isoformat())
    parser.add_argument("--use-llm", action="store_true", help="Use GROQ_API_KEY if configured")
    args = parser.parse_args()

    df = fetch_news_signals(start_date=args.start_date, end_date=args.end_date, use_llm=args.use_llm)
    active_days = int((df["article_count"] > 0).sum())
    print(f"Saved {len(df)} daily news rows ({active_days} days with articles) -> {NEWS_SIGNALS_PARQUET}")


if __name__ == "__main__":
    main()
