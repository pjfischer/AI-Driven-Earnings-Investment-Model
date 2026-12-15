"""Split an FMP transcript into speakers, roles, and prepared remarks versus Q&A."""

from __future__ import annotations

import re

import pandas as pd

from aim.data.fmp import executive_roles

SPEAKER_RE = re.compile(r"(?m)^([A-Z][A-Za-z0-9 .'\-]{0,60}):\s*")
QUESTION_RE = re.compile(
    r"\b(question|q\s*&\s*a|q&a|open the (line|floor)|first question|questions)\b",
    re.IGNORECASE,
)


def split_turns(content: str) -> list[tuple[str, str]]:
    """Return ``(speaker, text)`` turns. Text before the first speaker is dropped."""
    matches = list(SPEAKER_RE.finditer(content or ""))
    turns: list[tuple[str, str]] = []
    for index, match in enumerate(matches):
        start = match.end()
        end = matches[index + 1].start() if index + 1 < len(matches) else len(content)
        text = content[start:end].strip()
        if text:
            turns.append((match.group(1).strip(), text))
    return turns


def _is_operator(name: str) -> bool:
    return name.strip().lower() in {"operator", "moderator"}


def _last_name(name: str) -> str:
    parts = [part for part in name.replace(",", " ").split() if part]
    return parts[-1].lower() if parts else ""


def assign_roles(turns: list[tuple[str, str]], roles_by_last_name: dict[str, str]) -> list[dict]:
    """Label each turn and cut Q&A at the operator's question handoff, or the first analyst."""
    qa_start = None
    for index, (name, text) in enumerate(turns):
        if _is_operator(name) and QUESTION_RE.search(text):
            qa_start = index + 1
            break
    if qa_start is None:
        for index, (name, _text) in enumerate(turns):
            if _is_operator(name):
                continue
            role = roles_by_last_name.get(_last_name(name))
            if role not in {"ceo", "cfo"}:
                qa_start = index
                break
    records = []
    for index, (name, text) in enumerate(turns):
        if _is_operator(name):
            role = "operator"
        else:
            role = roles_by_last_name.get(_last_name(name), "unknown")
        section = "prepared"
        if qa_start is not None and index >= qa_start:
            section = "qa"
            if role == "unknown":
                role = "analyst"
        records.append({"speaker": name, "role": role, "section": section, "text": text, "turn": index})
    return records


def parse_transcript(content: str, executives: pd.DataFrame | None = None) -> list[dict]:
    roles = executive_roles(executives if executives is not None else pd.DataFrame())
    return assign_roles(split_turns(content), roles)


def parse_frame(transcripts: pd.DataFrame, executives: pd.DataFrame | None = None) -> pd.DataFrame:
    """Expand a transcript table into one row per speaker turn."""
    columns = ["symbol", "year", "quarter", "call_date", "speaker", "role", "section", "text", "turn"]
    if transcripts is None or transcripts.empty:
        return pd.DataFrame(columns=columns)
    execs = executives if executives is not None else pd.DataFrame(columns=["symbol", "name", "title"])
    rows = []
    for record in transcripts.itertuples(index=False):
        symbol = record.symbol
        people = execs[execs["symbol"] == symbol] if "symbol" in execs.columns else execs
        for turn in parse_transcript(str(record.content), people):
            rows.append(
                {
                    "symbol": symbol,
                    "year": int(record.year),
                    "quarter": int(record.quarter),
                    "call_date": pd.Timestamp(record.call_date),
                    "speaker": turn["speaker"],
                    "role": turn["role"],
                    "section": turn["section"],
                    "text": turn["text"],
                    "turn": turn["turn"],
                }
            )
    if not rows:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame(rows)
