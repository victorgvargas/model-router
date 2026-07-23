"""Catalog of currently-served Claude models, ordered cheapest first.

Prices are USD per million tokens. Verified against the claude-api skill
catalog (cached 2026-06-24). Re-check against the Models API or
platform.claude.com/docs/en/about-claude/models/overview before trusting
these for billing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date


@dataclass(frozen=True)
class Model:
    id: str
    name: str
    input_price: float
    output_price: float
    context_window: int
    max_output: int
    # Effort levels the model accepts, weakest first. Empty = no effort param.
    efforts: tuple[str, ...]
    # Highest image edge in pixels the model ingests without downscaling.
    max_image_edge: int
    thinking: str  # "none" | "adaptive" | "always"
    notes: str = ""
    # Introductory pricing that reverts on a known date.
    intro_input_price: float | None = None
    intro_output_price: float | None = None
    intro_until: date | None = None

    def prices(self, on: date | None = None) -> tuple[float, float]:
        """Input/output price per 1M tokens, honouring active intro pricing."""
        if self.intro_until is None:
            return self.input_price, self.output_price
        on = on or date.today()
        if on <= self.intro_until:
            return (
                self.intro_input_price or self.input_price,
                self.intro_output_price or self.output_price,
            )
        return self.input_price, self.output_price


HAIKU = Model(
    id="claude-haiku-4-5",
    name="Claude Haiku 4.5",
    input_price=1.00,
    output_price=5.00,
    context_window=200_000,
    max_output=64_000,
    efforts=(),  # no effort param; thinking via budget_tokens only
    max_image_edge=1568,
    thinking="none",
    notes="Cheapest tier. No effort parameter, no adaptive thinking.",
)

SONNET = Model(
    id="claude-sonnet-5",
    name="Claude Sonnet 5",
    input_price=3.00,
    output_price=15.00,
    intro_input_price=2.00,
    intro_output_price=10.00,
    intro_until=date(2026, 8, 31),
    context_window=1_000_000,
    max_output=128_000,
    efforts=("low", "medium", "high", "xhigh", "max"),
    max_image_edge=2576,
    thinking="adaptive",
    notes="Near-Opus quality on coding/agentic work at Sonnet cost. "
    "Adaptive thinking runs by default when `thinking` is omitted.",
)

OPUS = Model(
    id="claude-opus-4-8",
    name="Claude Opus 4.8",
    input_price=5.00,
    output_price=25.00,
    context_window=1_000_000,
    max_output=128_000,
    efforts=("low", "medium", "high", "xhigh", "max"),
    max_image_edge=2576,
    thinking="adaptive",
    notes="Most capable Opus tier. Long-horizon autonomy, memory, knowledge work. "
    "Supports fast mode (beta) and mid-conversation system messages.",
)

FABLE = Model(
    id="claude-fable-5",
    name="Claude Fable 5",
    input_price=10.00,
    output_price=50.00,
    context_window=1_000_000,
    max_output=128_000,
    efforts=("low", "medium", "high", "xhigh", "max"),
    max_image_edge=2576,
    thinking="always",
    notes="Frontier tier. Thinking is always on (any `thinking` config errors). "
    "Requires 30-day data retention; may return stop_reason='refusal'.",
)

# Cheapest first. The router walks this list and stops at the first model that
# clears every hard constraint and the complexity threshold.
LADDER: list[Model] = [HAIKU, SONNET, OPUS, FABLE]

BY_ID: dict[str, Model] = {m.id: m for m in LADDER}

# Rough output-token multipliers per effort level, used only for cost
# *estimation*. Effort raises thinking spend, and thinking bills as output.
# These are field heuristics, not published figures -- calibrate on your own
# traffic before relying on them.
EFFORT_TOKEN_MULTIPLIER: dict[str, float] = {
    "none": 1.0,
    "low": 1.0,
    "medium": 1.6,
    "high": 2.5,
    "xhigh": 4.0,
    "max": 6.0,
}

_MULTIPLIER_NOTE = (
    "effort multipliers are estimates, not published rates -- calibrate on real traffic"
)


def cost(
    model: Model,
    input_tokens: int,
    output_tokens: int,
    effort: str = "none",
    cached_input_tokens: int = 0,
    on: date | None = None,
) -> float:
    """Estimated USD for one request. Cache reads bill at ~0.1x input."""
    in_price, out_price = model.prices(on)
    mult = EFFORT_TOKEN_MULTIPLIER.get(effort, 1.0)
    fresh_in = max(0, input_tokens - cached_input_tokens)
    return (
        fresh_in / 1e6 * in_price
        + cached_input_tokens / 1e6 * in_price * 0.1
        + output_tokens * mult / 1e6 * out_price
    )
