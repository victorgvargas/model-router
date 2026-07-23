"""Pick the cheapest Claude model+effort rung that can still do the job.

The core idea: a model and an effort level are not independent choices. Raising
effort on a cheap model and switching to a stronger model both buy capability,
and both cost money -- so they belong on one ladder. This module enumerates
every (model, effort) rung, drops the ones that violate a hard constraint,
keeps the ones whose capability clears the task's demand, and returns the
cheapest survivor.

That ordering is what makes the answers non-obvious. Sonnet at `max` effort
scores about the same as Opus at `low`, but on an output-heavy request Opus-low
is the cheaper of the two, because effort multiplies output tokens and output
tokens are where the money is.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date

from models import BY_ID, LADDER, Model, cost

# Capability of each rung on a 0-15 scale, aligned with Demand.score() below.
# These are judgement calls, not measurements. Tune them against your own evals:
# this table is the single place where "how strong is X really" is encoded.
CAPABILITY: dict[tuple[str, str], int] = {
    ("claude-haiku-4-5", "none"): 2,
    ("claude-sonnet-5", "low"): 5,
    ("claude-sonnet-5", "medium"): 6,
    ("claude-sonnet-5", "high"): 8,
    ("claude-sonnet-5", "xhigh"): 9,
    ("claude-sonnet-5", "max"): 10,
    ("claude-opus-4-8", "low"): 10,
    ("claude-opus-4-8", "medium"): 11,
    ("claude-opus-4-8", "high"): 12,
    ("claude-opus-4-8", "xhigh"): 13,
    ("claude-opus-4-8", "max"): 14,
    ("claude-fable-5", "low"): 13,
    ("claude-fable-5", "medium"): 14,
    ("claude-fable-5", "high"): 15,
    ("claude-fable-5", "xhigh"): 15,
    ("claude-fable-5", "max"): 15,
}

# Effort levels that a latency-sensitive caller should not be handed.
SLOW_EFFORTS = {"xhigh", "max"}


@dataclass
class Demand:
    """How hard the task is, on five axes scored 0-3 (none / mild / real / extreme)."""

    reasoning: int = 0  # multi-step derivation, proofs, novel algorithms
    agentic: int = 0  # length + autonomy of the tool-calling loop
    ambiguity: int = 0  # how underspecified the goal is
    stakes: int = 0  # cost of a wrong answer that ships
    breadth: int = 0  # how much material must be held in view at once

    WEIGHTS = {
        "reasoning": 0.30,
        "agentic": 0.25,
        "stakes": 0.20,
        "ambiguity": 0.15,
        "breadth": 0.10,
    }

    def score(self) -> float:
        """Weighted demand on the same 0-15 scale as CAPABILITY."""
        total = sum(
            self.WEIGHTS[axis] * min(3, max(0, getattr(self, axis)))
            for axis in self.WEIGHTS
        )
        return round(total * 5, 2)


@dataclass
class Task:
    """Everything the router needs to know about the request you're about to send."""

    description: str = ""
    demand: Demand = field(default_factory=Demand)

    # Token shape. Drives both the hard constraints and the cost comparison.
    input_tokens: int = 2_000
    output_tokens: int = 1_000
    cached_input_tokens: int = 0

    # Hard constraints.
    max_image_edge: int = 0  # longest edge of any image you send, in pixels
    needs_effort_control: bool = False  # you must be able to dial effort/adaptive thinking
    latency_sensitive: bool = False  # interactive/chat/voice -- no xhigh, no max
    pin: str | None = None  # a model id the caller insists on

    # Fable 5 is deliberately not on the automatic ladder. It is not the default
    # upgrade path above Opus: it costs 2x, requires 30-day data retention, and
    # can refuse outright. Opt in explicitly or you will never be routed there.
    allow_frontier: bool = False

    def context_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


@dataclass
class Rung:
    model: Model
    effort: str
    capability: int
    est_cost: float


@dataclass
class Decision:
    rung: Rung
    demand: float
    alternatives: list[Rung]
    excluded: list[tuple[str, str]]  # (rung label, why it was dropped)
    warnings: list[str]

    @property
    def model(self) -> Model:
        return self.rung.model

    @property
    def effort(self) -> str:
        return self.rung.effort


def _rungs(model: Model) -> list[str]:
    return list(model.efforts) or ["none"]


def _label(model: Model, effort: str) -> str:
    return f"{model.id} @ {effort}" if effort != "none" else model.id


def route(task: Task, on: date | None = None) -> Decision:
    """Return the cheapest rung that clears every constraint and the demand bar."""
    demand = task.demand.score()
    warnings: list[str] = []
    excluded: list[tuple[str, str]] = []
    allowed: list[Rung] = []  # cleared the hard constraints
    viable: list[Rung] = []  # ...and also cleared the demand bar

    if task.pin and task.pin not in BY_ID:
        raise ValueError(
            f"unknown model id {task.pin!r}; known ids: {', '.join(BY_ID)}"
        )

    for model in LADDER:
        if task.pin and model.id != task.pin:
            continue
        if model.id == "claude-fable-5" and not (task.allow_frontier or task.pin):
            excluded.append(
                (model.id, "frontier tier is opt-in (allow_frontier / --allow-frontier)")
            )
            continue

        # --- hard constraints: violating any of these means the call fails or
        # silently degrades, so no amount of cost saving can justify the rung.
        if task.context_tokens() > model.context_window:
            excluded.append(
                (
                    model.id,
                    f"needs {task.context_tokens():,} tokens of context, "
                    f"window is {model.context_window:,}",
                )
            )
            continue
        if task.output_tokens > model.max_output:
            excluded.append(
                (
                    model.id,
                    f"needs {task.output_tokens:,} output tokens, cap is {model.max_output:,}",
                )
            )
            continue
        if task.max_image_edge > model.max_image_edge:
            excluded.append(
                (
                    model.id,
                    f"image is {task.max_image_edge}px on the long edge, "
                    f"model ingests {model.max_image_edge}px",
                )
            )
            continue
        if task.needs_effort_control and not model.efforts:
            excluded.append(
                (model.id, "no effort parameter / no adaptive thinking")
            )
            continue

        for effort in _rungs(model):
            if task.latency_sensitive and effort in SLOW_EFFORTS:
                excluded.append(
                    (_label(model, effort), "too slow for a latency-sensitive path")
                )
                continue
            cap = CAPABILITY[(model.id, effort)]
            rung = Rung(
                model=model,
                effort=effort,
                capability=cap,
                est_cost=cost(
                    model,
                    task.input_tokens,
                    task.output_tokens,
                    effort=effort,
                    cached_input_tokens=task.cached_input_tokens,
                    on=on,
                ),
            )
            allowed.append(rung)
            if cap + 1e-9 < demand:
                excluded.append(
                    (_label(model, effort), f"capability {cap} below demand {demand}")
                )
                continue
            viable.append(rung)

    if not allowed:
        # Constraints, not difficulty, eliminated everything. There is no rung to
        # fall back to, so this genuinely cannot be served.
        detail = "\n  ".join(f"{lbl}: {why}" for lbl, why in excluded)
        subject = f"{task.pin} cannot" if task.pin else "no model can"
        raise ValueError(f"{subject} serve this task:\n  {detail}")

    if not viable:
        # Every allowed rung is below the demand bar. Don't fail -- hand back the
        # strongest thing available and say plainly that it may not be enough.
        ceiling = max(r.capability for r in allowed)
        viable = [r for r in allowed if r.capability == ceiling]
        warnings.append(
            f"demand {demand} exceeds the strongest available rung (capability {ceiling}). "
            "This task may be past what the selected model can do."
        )
        if not task.allow_frontier and not task.pin:
            warnings.append(
                "claude-fable-5 sits above this rung -- pass allow_frontier if the "
                "task warrants the frontier tier (2x Opus pricing, 30-day retention)"
            )

    # Cheapest first; break ties by preferring the *lower* capability rung, so a
    # tie never silently buys headroom you aren't paying attention to.
    viable.sort(key=lambda r: (round(r.est_cost, 6), r.capability))
    chosen, *rest = viable

    if task.output_tokens > 16_000:
        warnings.append(
            f"{task.output_tokens:,} output tokens: stream this request "
            "(non-streaming calls this large hit SDK HTTP timeouts)"
        )
    if chosen.model.id == "claude-fable-5":
        warnings.append(
            "Fable 5 requires 30-day data retention and can return "
            "stop_reason='refusal' -- handle that before reading content, and "
            "consider a server-side fallback to claude-opus-4-8"
        )
    if chosen.capability - demand >= 3:
        warnings.append(
            f"cheapest viable rung overshoots demand by {chosen.capability - demand:.1f} "
            "points -- a hard constraint, not the task itself, is setting the floor"
        )
    if task.latency_sensitive and chosen.model.id == "claude-opus-4-8":
        warnings.append(
            "latency-sensitive and on Opus 4.8: fast mode (beta 'fast-mode-2026-02-01', "
            "speed='fast') runs the same model ~2.5x faster at premium pricing"
        )

    return Decision(
        rung=chosen,
        demand=demand,
        alternatives=rest[:4],
        excluded=excluded,
        warnings=warnings,
    )


# --------------------------------------------------------------------------
# Zero-cost demand inference: keyword heuristics over the task description.
# Crude on purpose. It is a starting point you override, or you call
# classify.py to have Haiku score the axes instead.
# --------------------------------------------------------------------------

_PATTERNS: dict[str, list[tuple[str, int]]] = {
    "reasoning": [
        (r"\b(classif|categor|label|tag|extract|parse|format|translat|rephras|summar)\w*", 0),
        # "review" is verb-gated: "review the auth module" is analysis work,
        # "classify this review" is not. Bare \breview\b would conflate them.
        (r"\b(explain|compare|analy[sz]e|refactor|debug)\w*|\b(code review|review (the|this|my|our|these|all))\b", 1),
        (r"\b(design|architect|prove|derive|optimi[sz]e|root.?cause|migrat|re-?write|re-?architect)\w*", 2),
        (r"\b(novel|research|from scratch|unsolved|state.of.the.art)\b", 3),
    ],
    "agentic": [
        (r"\b(one.?shot|single (call|turn|question))\b", 0),
        (r"\b(tool|search|fetch|look ?up|query)\w*", 1),
        (r"\b(agent|multi.?step|pipeline|workflow|orchestrat)\w*", 2),
        (r"\b(autonomous|long.?horizon|overnight|end.to.end|sub.?agent)\w*", 3),
    ],
    "ambiguity": [
        (r"\b(exactly|precisely|given|following (schema|format))\b", 0),
        (r"\b(figure out|decide|choose|recommend)\b", 2),
        (r"\b(open.?ended|explore|brainstorm|it depends|ambiguous|unclear)\b", 3),
    ],
    "stakes": [
        (r"\b(draft|scratch|throwaway|prototype|experiment)\w*", 0),
        (r"\b(test|staging|internal)\b", 1),
        (r"\b(production|customer.facing|ship|deploy|migrat)\w*", 2),
        (r"\b(security|financial|legal|medical|irreversible|destructive|compliance)\w*", 3),
    ],
    "breadth": [
        (r"\b(this (line|function|snippet|string|file))\b", 0),
        (r"\b(module|package|directory|several files)\b", 1),
        (r"\b(codebase|repo(sitory)?|monorepo|whole project|cross.?cutting)\b", 3),
    ],
}


# What an axis scores when the description says nothing about it. Absence of
# evidence means zero on most axes -- a task that never mentions tools has no
# tool loop. Stakes is the exception: nobody writes "and this matters", so
# defaulting it to 0 would route production work to the cheapest tier. Being
# wrong about stakes is asymmetric, so it starts at 1.
_DEFAULTS = {"reasoning": 0, "agentic": 0, "ambiguity": 0, "stakes": 1, "breadth": 0}


def infer_demand(description: str) -> Demand:
    """Guess the five axes from free text. Highest-matching pattern per axis wins."""
    text = description.lower()
    scores: dict[str, int] = {}
    for axis, patterns in _PATTERNS.items():
        hits = [level for pattern, level in patterns if re.search(pattern, text)]
        scores[axis] = max(hits) if hits else _DEFAULTS[axis]
    return Demand(**scores)
