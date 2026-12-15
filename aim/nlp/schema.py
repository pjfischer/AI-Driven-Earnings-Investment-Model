"""Fixed extraction schema. A missing field is rejected. A numeric score outside its range is clipped."""

from __future__ import annotations

PROMPT_VERSION = "v2"

GUIDANCE_ACTIONS = ("raised", "maintained", "cut", "absent")

# key -> (kind, low, high) or ("enum", values) or ("phrases", max_items)
SCHEMA: dict[str, tuple] = {
    "guidance_action": ("enum", GUIDANCE_ACTIONS),
    "revenue_outlook": ("float", -1.0, 1.0),
    "margin_outlook": ("float", -1.0, 1.0),
    "capex_outlook": ("float", -1.0, 1.0),
    "demand_outlook": ("float", -1.0, 1.0),
    "guidance_confidence": ("float", 0.0, 1.0),
    "uncertainty": ("float", 0.0, 1.0),
    "qa_specificity": ("float", 0.0, 1.0),
    "avoided_questions": ("int", 0, 50),
    "analyst_disagreement": ("float", 0.0, 1.0),
    "new_products": ("float", 0.0, 1.0),
    "competitive_pressure": ("float", 0.0, 1.0),
    "pricing_power": ("float", -1.0, 1.0),
    "supply_constraint": ("float", 0.0, 1.0),
    "ai_automation": ("float", 0.0, 1.0),
    "customer_concentration": ("float", 0.0, 1.0),
    "financial_risk": ("float", 0.0, 1.0),
    "new_phrases": ("phrases", 12),
    "dropped_phrases": ("phrases", 12),
}

NUMERIC_FIELDS = [key for key, spec in SCHEMA.items() if spec[0] in {"float", "int"}]


class LLMSchemaError(ValueError):
    """The instruction model returned JSON that does not match the schema."""


def validate_extraction(payload: object) -> dict:
    if not isinstance(payload, dict):
        raise LLMSchemaError("response is not a JSON object")
    cleaned: dict = {}
    for key, spec in SCHEMA.items():
        if key not in payload:
            raise LLMSchemaError(f"missing {key}")
        cleaned[key] = _coerce(key, payload[key], spec)
    return cleaned


def _coerce(key: str, value, spec: tuple):
    kind = spec[0]
    if kind == "enum":
        return _enum(key, value, spec[1])
    if kind == "float":
        low, high = spec[1], spec[2]
        number = _float_score(key, value, low, high)
        return float(min(max(number, low), high))
    if kind == "int":
        try:
            number = int(value)
        except (TypeError, ValueError) as exc:
            raise LLMSchemaError(f"{key} is not an integer") from exc
        low, high = spec[1], spec[2]
        if number < low or number > high:
            raise LLMSchemaError(f"{key} {number} is outside [{low}, {high}]")
        return number
    if kind == "phrases":
        return _phrases(key, value, spec[1])
    raise LLMSchemaError(f"unknown schema kind for {key}")


def _enum(key: str, value, allowed: tuple) -> str:
    text = str(value).strip().lower()
    if text in allowed:
        return text
    if "raised" in allowed:
        if any(word in text for word in ("rais", "increas", "higher", "upward")):
            return "raised"
        if any(word in text for word in ("cut", "lower", "reduc", "decreas", "downward")):
            return "cut"
        if any(word in text for word in ("maintain", "reaffirm", "unchanged", "reiterate")):
            return "maintained"
        if any(word in text for word in ("absent", "none", "no guidance", "not provided", "withdraw")):
            return "absent"
    raise LLMSchemaError(f"{key} must be one of {allowed}")


def _float_score(key: str, value, low: float, high: float) -> float:
    """Accept a number, a short qualitative word, or a list of phrases."""
    if value is None:
        return (low + high) / 2
    if isinstance(value, bool):
        return high if value else max(low, 0.0)
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, list):
        count = len([item for item in value if str(item).strip()])
        return 0.0 if count == 0 else min(high, max(low, count / 3))
    if isinstance(value, str):
        text = value.strip().lower()
        if not text or text in {"none", "n/a", "na", "null", "unknown", "absent"}:
            return (low + high) / 2
        try:
            return float(text)
        except ValueError:
            pass
        if any(word in text for word in ("moderate", "medium", "stable", "maintain", "flat", "neutral", "unchanged", "mixed")):
            return (low + high) / 2
        if any(word in text for word in ("high", "strong", "positive", "increas", "higher", "significant")):
            return high
        if any(word in text for word in ("low", "weak", "negative", "decreas", "lower", "minimal")):
            return low
    raise LLMSchemaError(f"{key} is not a number ({value!r})")


def _phrases(key: str, value, limit: int) -> list[str]:
    if isinstance(value, str):
        value = [value] if value.strip() else []
    if not isinstance(value, list):
        raise LLMSchemaError(f"{key} must be a list of strings")
    phrases = []
    for item in value:
        text = str(item).strip()
        if not text:
            continue
        phrases.append(text[:80])
        if len(phrases) >= limit:
            break
    return phrases


def extraction_prompt(prepared: str, qa: str, prior_summary: str) -> str:
    keys = ", ".join(SCHEMA)
    return (
        "You extract investment signals from an earnings call. "
        "Reply with one JSON object and no other text. "
        f"Keys: {keys}. "
        "guidance_action is raised, maintained, cut, or absent. "
        "Every field except guidance_action, avoided_questions, new_phrases, and "
        "dropped_phrases is one number, never a list or a sentence. "
        "Outlook, pricing_power, and similar signed scores are from -1 (worse) to 1 (better). "
        "new_products is 0 when none are discussed and 1 for a major launch. "
        "Confidence, uncertainty, specificity, disagreement, constraints, "
        "and risk scores are from 0 to 1. competitive_pressure is 0 when competition "
        "is weak and 1 when it is severe, never a negative number. avoided_questions is a count. "
        "new_phrases and dropped_phrases are short lists of wording that appeared "
        "or disappeared versus the prior call. "
        "Do not treat a repeated disclosure as new.\n\n"
        f"Prior call summary:\n{prior_summary or 'none'}\n\n"
        f"Prepared remarks:\n{prepared}\n\n"
        f"Analyst questions and answers:\n{qa}"
    )
