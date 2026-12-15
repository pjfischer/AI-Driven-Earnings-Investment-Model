"""Speaker splits, score scales, and the cached instruction-model contract."""

import json

import pandas as pd
import pytest
import requests

from aim.nlp.changes import sentiment_change
from aim.nlp.llm import LLMClient, LLMConnectionError, transcript_hash
from aim.nlp.schema import LLMSchemaError, PROMPT_VERSION, validate_extraction
from aim.nlp.score import score_calls
from aim.nlp.segment import parse_transcript
from aim.nlp.sentiment import clip_tone, score_record

TRANSCRIPT = """
Operator: Good afternoon and welcome.
Tim Cook: We see strong customer demand and revenue growth.
Luca Maestri: Operating margins expanded.
Operator: We will now open the line for questions.
Katy Huberty: What is your outlook for demand?
Tim Cook: Demand is stable. I would rather not give a number.
"""


def _executives():
    return pd.DataFrame(
        {
            "symbol": ["AAPL", "AAPL"],
            "name": ["Tim Cook", "Luca Maestri"],
            "title": ["Chief Executive Officer", "Chief Financial Officer"],
        }
    )


def test_parser_splits_roles_and_qa():
    turns = parse_transcript(TRANSCRIPT, _executives())
    by_speaker = {turn["speaker"]: turn for turn in turns}
    assert by_speaker["Tim Cook"]["role"] == "ceo"
    assert by_speaker["Luca Maestri"]["role"] == "cfo"
    assert by_speaker["Katy Huberty"]["role"] == "analyst"
    assert by_speaker["Katy Huberty"]["section"] == "qa"
    assert by_speaker["Luca Maestri"]["section"] == "prepared"
    assert all(turn["role"] != "operator" or turn["speaker"] == "Operator" for turn in turns)


def test_tone_is_bounded():
    assert clip_tone(0.8, 0.1) == pytest.approx(0.7)
    assert score_record(1.2, 0.0, 0.0)["tone"] == 1.0
    assert score_record(0.0, 2.0, 0.0)["tone"] == -1.0
    assert sentiment_change(0.4, -0.9) == pytest.approx(1.0)


def _payload(**overrides):
    base = {
        "guidance_action": "maintained",
        "revenue_outlook": 0.2,
        "margin_outlook": 0.1,
        "capex_outlook": 0.0,
        "demand_outlook": 0.3,
        "guidance_confidence": 0.6,
        "uncertainty": 0.2,
        "qa_specificity": 0.7,
        "avoided_questions": 1,
        "analyst_disagreement": 0.2,
        "new_products": 0.4,
        "competitive_pressure": 0.3,
        "pricing_power": 0.2,
        "supply_constraint": 0.1,
        "ai_automation": 0.5,
        "customer_concentration": 0.1,
        "financial_risk": 0.2,
        "new_phrases": ["stable demand"],
        "dropped_phrases": ["strong customer demand"],
    }
    base.update(overrides)
    return base


def test_schema_clips_an_out_of_range_score():
    validate_extraction(_payload())
    assert validate_extraction(_payload(guidance_confidence=1.4))["guidance_confidence"] == pytest.approx(1.0)
    assert validate_extraction(_payload(competitive_pressure=-1.0))["competitive_pressure"] == pytest.approx(0.0)
    with pytest.raises(LLMSchemaError):
        validate_extraction({key: value for key, value in _payload().items() if key != "uncertainty"})


def test_schema_accepts_a_product_list_and_a_qualitative_word():
    payload = _payload(new_products=["MassHunter", "ICP-MS"], capex_outlook="stable")
    cleaned = validate_extraction(payload)
    assert cleaned["new_products"] == pytest.approx(2 / 3)
    assert cleaned["capex_outlook"] == pytest.approx(0.0)
    assert validate_extraction(_payload(uncertainty=None))["uncertainty"] == pytest.approx(0.5)


class _Response:
    def __init__(self, body: dict):
        self.status_code = 200
        self._body = body

    def json(self):
        return self._body


class _Session:
    def __init__(self, content: str):
        self.calls = 0
        self.content = content

    def post(self, url, json=None, timeout=None):
        self.calls += 1
        return _Response({"choices": [{"message": {"content": self.content}}]})


def test_a_later_success_clears_a_connection_failure(tmp_path):
    class _Flaky:
        def __init__(self):
            self.calls = 0

        def post(self, url, json=None, timeout=None):
            self.calls += 1
            if self.calls == 1:
                raise requests.ConnectionError("down")
            return _Response({"choices": [{"message": {"content": json_payload}}]})

    json_payload = json.dumps(_payload())
    client = LLMClient("http://127.0.0.1:8000/v1", "local", tmp_path / "flaky", session=_Flaky())
    with pytest.raises(LLMConnectionError):
        client.extract("first", "prepared", "qa", "")
    assert client.connection_failed
    client.extract("second", "prepared", "qa", "")
    assert client.connection_failed is False


def test_llm_cache_and_schema_retry(tmp_path):
    session = _Session(json.dumps(_payload()))
    client = LLMClient("http://127.0.0.1:8000/v1", "local", tmp_path, session=session)
    first = client.extract("call text", "prepared", "qa", "")
    second = client.extract("call text", "prepared", "qa", "")
    assert first["guidance_action"] == "maintained"
    assert session.calls == 1
    assert second == first
    assert (tmp_path / PROMPT_VERSION / f"{transcript_hash('call text')}.json").exists()

    bad = _Session("{not json")
    client = LLMClient("http://127.0.0.1:8000/v1", "local", tmp_path / "bad", session=bad)
    with pytest.raises(LLMSchemaError):
        client.extract("other", "prepared", "qa", "")
    assert bad.calls == 2


def test_score_calls_average_ceo_and_cfo():
    segments = pd.DataFrame(
        [
            {"symbol": "AAPL", "year": 2024, "quarter": 1, "call_date": "2024-02-01", "speaker": "Tim Cook", "role": "ceo", "section": "prepared", "text": "demand", "turn": 0},
            {"symbol": "AAPL", "year": 2024, "quarter": 1, "call_date": "2024-02-01", "speaker": "Luca Maestri", "role": "cfo", "section": "prepared", "text": "margins", "turn": 1},
            {"symbol": "AAPL", "year": 2024, "quarter": 1, "call_date": "2024-02-01", "speaker": "Katy Huberty", "role": "analyst", "section": "qa", "text": "question", "turn": 2},
        ]
    )
    transcripts = pd.DataFrame(
        [{"symbol": "AAPL", "year": 2024, "quarter": 1, "call_date": "2024-02-01", "content": "Tim Cook: demand"}]
    )

    def scorer(text: str) -> dict:
        if "question" in text:
            return score_record(0.1, 0.6, 0.3)
        return score_record(0.7, 0.1, 0.2)

    frame = score_calls(segments, scorer, None, transcripts)
    assert frame.loc[0, "management_sentiment"] == pytest.approx(0.6)
    assert frame.loc[0, "analyst_tone"] == pytest.approx(0.1 - 0.6)


def test_cached_call_is_not_scored_again(tmp_path):
    segments = pd.DataFrame(
        [
            {"symbol": "AAPL", "year": 2024, "quarter": 1, "call_date": "2024-02-01", "speaker": "Tim Cook", "role": "ceo", "section": "prepared", "text": "demand", "turn": 0},
        ]
    )
    transcripts = pd.DataFrame(
        [{"symbol": "AAPL", "year": 2024, "quarter": 1, "call_date": "2024-02-01", "content": "Tim Cook: demand"}]
    )
    session = _Session(json.dumps(_payload()))
    client = LLMClient("http://127.0.0.1:8000/v1", "local", tmp_path, session=session)

    def scorer(_text: str) -> dict:
        return score_record(0.7, 0.1, 0.2)

    first = score_calls(segments, scorer, client, transcripts)
    assert session.calls == 1

    def rescore(_text: str) -> dict:
        raise AssertionError("cached call was scored again")

    second = score_calls(segments, rescore, client, transcripts, existing=first)
    assert second.loc[0, "management_sentiment"] == pytest.approx(0.6)
    assert second.loc[0, "new_phrases"] == "stable demand"
    assert session.calls == 1
