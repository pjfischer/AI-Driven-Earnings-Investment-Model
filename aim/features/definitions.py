"""Written definitions and fixed scales for every model feature."""

from __future__ import annotations

# name -> (low, high or None when unbounded, definition)
FEATURE_SPECS: dict[str, tuple] = {
    "management_sentiment": (
        -1.0,
        1.0,
        "Mean FinBERT tone, P(positive) minus P(negative), of CEO and CFO turns.",
    ),
    "sentiment_change": (
        -1.0,
        1.0,
        "Change in management sentiment versus the prior earnings call, clipped to [-1, 1].",
    ),
    "uncertainty": (
        0.0,
        1.0,
        "Instruction-model score for hedging, qualified language, and lack of conviction.",
    ),
    "guidance_confidence": (
        0.0,
        1.0,
        "Instruction-model confidence in the forward outlook. 1 is a specific, committed outlook.",
    ),
    "guidance_direction": (
        -1.0,
        1.0,
        "Raised guidance is 1, maintained is 0, cut is -1. Absent guidance is missing.",
    ),
    "analyst_tone": (
        -1.0,
        1.0,
        "Mean FinBERT tone of analyst questions in the Q&A section.",
    ),
    "competitive_position": (
        -1.0,
        1.0,
        "Pricing power minus competitive pressure, clipped to [-1, 1]. Higher is a stronger position.",
    ),
    "demand_outlook": (
        -1.0,
        1.0,
        "Instruction-model view of expected customer demand versus a neutral baseline.",
    ),
    "financial_risk": (
        0.0,
        1.0,
        "Instruction-model score for balance-sheet, liquidity, and covenant language.",
    ),
    "qa_specificity": (
        0.0,
        1.0,
        "How specific management's answers were. 0 is vague, 1 is numeric and direct.",
    ),
    "answer_avoidance": (
        0.0,
        1.0,
        "Share of a five-question cap that management did not answer directly.",
    ),
    "analyst_disagreement": (
        0.0,
        1.0,
        "Instruction-model score for conflict between an analyst's premise and the reply.",
    ),
    "guidance_surprise": (
        -2.0,
        2.0,
        "Change in guidance direction versus the prior call. A raise after a cut is +2.",
    ),
    "analyst_eps_surprise": (
        None,
        None,
        "Percent EPS surprise versus the consensus on the latest announcement dated on or before the call.",
    ),
    "is_new_information": (
        0.0,
        1.0,
        "0 when guidance is unchanged and demand, revenue, margin, and capex outlooks all moved by less than 0.15. 1 otherwise.",
    ),
    "revenue_growth": (
        None,
        None,
        "Year-over-year revenue growth from quarterly filings whose filing date is on or before the call.",
    ),
    "revenue_acceleration": (
        None,
        None,
        "Change in year-over-year revenue growth versus the prior filed quarter.",
    ),
    "eps_growth": (
        None,
        None,
        "Year-over-year diluted EPS growth from filings available at the call.",
    ),
    "operating_margin": (
        None,
        None,
        "Operating income divided by revenue for the latest filed quarter.",
    ),
    "fcf_margin": (
        None,
        None,
        "Free cash flow divided by revenue for the latest filed quarter.",
    ),
    "roic": (
        None,
        None,
        "Operating income divided by equity plus debt, using the latest filed balance sheet.",
    ),
    "earnings_yield": (
        None,
        None,
        "Trailing four-quarter diluted EPS divided by the last close on or before the call.",
    ),
    "estimate_revision": (
        None,
        None,
        "Change in consensus EPS versus the prior announcement. Both dates are on or before the call.",
    ),
    "momentum_126d": (
        None,
        None,
        "Price return over the prior 126 sessions, ending at the last close on or before the call.",
    ),
}

TRANSCRIPT_FEATURES = [
    "management_sentiment",
    "sentiment_change",
    "uncertainty",
    "guidance_confidence",
    "guidance_direction",
    "analyst_tone",
    "competitive_position",
    "demand_outlook",
    "financial_risk",
    "qa_specificity",
    "answer_avoidance",
    "analyst_disagreement",
    "guidance_surprise",
    "analyst_eps_surprise",
    "is_new_information",
]

FUNDAMENTAL_FEATURES = [
    "revenue_growth",
    "revenue_acceleration",
    "eps_growth",
    "operating_margin",
    "fcf_margin",
    "roic",
    "earnings_yield",
]

REVISION_FEATURES = ["estimate_revision"]
MOMENTUM_FEATURES = ["momentum_126d"]
MODEL_FEATURES = TRANSCRIPT_FEATURES + FUNDAMENTAL_FEATURES + REVISION_FEATURES + MOMENTUM_FEATURES

GUIDANCE_DIRECTION = {"raised": 1.0, "maintained": 0.0, "cut": -1.0, "absent": None}
