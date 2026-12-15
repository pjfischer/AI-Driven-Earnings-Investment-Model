"""Score parsed turns with FinBERT and the local instruction model."""

from __future__ import annotations

import logging

import pandas as pd

from aim.nlp.changes import language_change, sentiment_change
from aim.nlp.llm import LLMClient, LLMConnectionError
from aim.nlp.schema import LLMSchemaError
from aim.nlp.sentiment import average_scores

log = logging.getLogger(__name__)

ROLE_FIELDS = {
    "ceo": "ceo_tone",
    "cfo": "cfo_tone",
    "analyst": "analyst_tone",
}


def _section_text(group: pd.DataFrame, section: str, limit: int) -> str:
    parts = group.loc[group["section"] == section, "text"].astype(str).tolist()
    return "\n".join(parts)[:limit]


def _role_tone(group: pd.DataFrame, role: str, scorer) -> float:
    texts = group.loc[group["role"] == role, "text"].astype(str).tolist()
    if not texts:
        return float("nan")
    return average_scores([scorer(text) for text in texts])["tone"]


def _call_key(symbol, year, quarter) -> tuple[str, int, int]:
    return (str(symbol), int(year), int(quarter))


def _existing_map(existing: pd.DataFrame | None) -> dict[tuple[str, int, int], dict]:
    if existing is None or existing.empty or not {"symbol", "year", "quarter"} <= set(existing.columns):
        return {}
    return {_call_key(row["symbol"], row["year"], row["quarter"]): row for row in existing.to_dict(orient="records")}


def _content_map(transcripts: pd.DataFrame | None) -> dict[tuple[str, int, int], str]:
    if transcripts is None or transcripts.empty or "content" not in transcripts.columns:
        return {}
    return {
        _call_key(row["symbol"], row["year"], row["quarter"]): str(row.get("content") or "")
        for row in transcripts.to_dict(orient="records")
    }


def _can_reuse(llm: LLMClient | None, content: str, stored: dict) -> bool:
    """Reuse a stored row when its instruction-model extraction is already cached."""
    if not stored:
        return False
    if llm is None:
        return True
    if not content:
        return True
    return llm.cache_path(content).exists()


def score_calls(
    segments: pd.DataFrame,
    scorer,
    llm: LLMClient | None,
    transcripts: pd.DataFrame,
    max_chars: int = 6000,
    existing: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """One row per earnings call.

    FinBERT runs for calls that are not already cached. If the instruction model
    is down, that call keeps empty extraction fields and the feature stage
    renormalizes around them. A cached call is copied forward so a later batch
    does not score it again.
    """
    if segments is None or segments.empty:
        return pd.DataFrame()
    stored = _existing_map(existing)
    content_by_key = _content_map(transcripts)
    rows = []
    prior_by_symbol: dict[str, dict] = {}
    ordered = segments.sort_values(["symbol", "call_date", "turn"])
    for (symbol, year, quarter), group in ordered.groupby(["symbol", "year", "quarter"], sort=False):
        key = _call_key(symbol, year, quarter)
        content = content_by_key.get(key, "")
        previous = stored.get(key)
        if previous is not None and _can_reuse(llm, content, previous):
            record = dict(previous)
            rows.append(record)
            prior_by_symbol[str(symbol)] = record
            continue
        ceo = _role_tone(group, "ceo", scorer)
        cfo = _role_tone(group, "cfo", scorer)
        analyst = _role_tone(group, "analyst", scorer)
        tones = [tone for tone in (ceo, cfo) if tone == tone]
        management = sum(tones) / len(tones) if tones else float("nan")
        prior = prior_by_symbol.get(str(symbol))
        record = {
            "symbol": symbol,
            "year": int(year),
            "quarter": int(quarter),
            "call_date": pd.Timestamp(group["call_date"].iloc[0]),
            "ceo_tone": ceo,
            "cfo_tone": cfo,
            "analyst_tone": analyst,
            "management_sentiment": management,
            "sentiment_change": sentiment_change(management, prior["management_sentiment"] if prior else float("nan")),
        }
        log.info("scoring %s %sQ%s", symbol, year, quarter)
        extraction = _extract(llm, content, group, prior, max_chars)
        record.update(extraction)
        record.update(language_change(extraction or None, prior))
        rows.append(record)
        prior_by_symbol[str(symbol)] = record
    frame = pd.DataFrame(rows)
    for column in ("new_phrases", "dropped_phrases"):
        if column in frame.columns:
            frame[column] = frame[column].map(_phrase_text)
    return frame


def _phrase_text(value) -> str:
    if isinstance(value, list):
        return "|".join(value)
    if value is None or (isinstance(value, float) and value != value):
        return ""
    return str(value)


def _extract(llm: LLMClient | None, content: str, group: pd.DataFrame, prior: dict | None, max_chars: int) -> dict:
    if llm is None or not content:
        return {}
    prepared = _section_text(group, "prepared", max_chars)
    qa = _section_text(group, "qa", max_chars)
    prior_summary = ""
    if prior:
        prior_summary = (
            f"guidance_action={prior.get('guidance_action')}, "
            f"demand_outlook={prior.get('demand_outlook')}, "
            f"management_sentiment={prior.get('management_sentiment')}"
        )
    try:
        return llm.extract(content, prepared, qa, prior_summary)
    except LLMConnectionError as exc:
        log.warning("%s", exc)
        return {}
    except LLMSchemaError as exc:
        log.warning("schema rejection for %s: %s", group["symbol"].iloc[0], exc)
        return {}
