"""Model list prices used for cost ESTIMATES (USD per 1M tokens).

Source (retrieved 2026-11-29): Groq models documentation https://console.groq.com/docs/models, "Production Models"
table, column "PRICE PER 1M TOKENS":
    openai/gpt-oss-120b  "$0.15 input  $0.60 output"
    openai/gpt-oss-20b   "$0.075 input $0.30 output"
Prompt caching, https://console.groq.com/docs/prompt-caching: supported for openai/gpt-oss-20b and openai/gpt-oss-120b;
"There is a 50% discount for cached input tokens." The cached-input price below is that 50 % applied to the input price
(our arithmetic; the page states the percentage, not a dollar figure). Same figures as Day 13 (retrieved 2026-11-26).

These are estimates of what the measured token usage would cost at the published price. They are not the amount
actually billed: the project runs on the learner's free Groq tier. For reasoning models (gpt-oss) completion_tokens
include the hidden reasoning tokens, which are billed as output.
"""

from __future__ import annotations

from dataclasses import dataclass

SOURCE = "https://console.groq.com/docs/models (prices), https://console.groq.com/docs/prompt-caching (50% cached-input discount)"
RETRIEVED = "2026-11-29"


@dataclass(frozen=True)
class Price:
    input: float  # USD per 1M uncached input tokens
    output: float  # USD per 1M output tokens (incl. reasoning tokens)
    cached_input: float  # USD per 1M cached input tokens


PRICES: dict[str, Price] = {
    "openai/gpt-oss-120b": Price(input=0.15, output=0.60, cached_input=0.075),
    "openai/gpt-oss-20b": Price(input=0.075, output=0.30, cached_input=0.0375),
}


@dataclass(frozen=True)
class Cost:
    prompt_usd: float
    completion_usd: float

    @property
    def total_usd(self) -> float:
        return self.prompt_usd + self.completion_usd


def estimate_cost(model: str, prompt_tokens: int, completion_tokens: int, cached_tokens: int = 0) -> Cost | None:
    """Cost of one call at list price; None when the model has no documented price (e.g. the scripted test model)."""
    p = PRICES.get(model)
    if p is None:
        return None
    cached = max(0, min(cached_tokens or 0, prompt_tokens))
    prompt_usd = ((prompt_tokens - cached) * p.input + cached * p.cached_input) / 1_000_000
    return Cost(prompt_usd=prompt_usd, completion_usd=completion_tokens * p.output / 1_000_000)
