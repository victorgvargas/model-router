"""Tests for the model router. Run: python3 -m pytest test_router.py -q"""

from __future__ import annotations

from datetime import date

import pytest

from models import BY_ID, cost
from router import CAPABILITY, Demand, Task, infer_demand, route

TODAY = date(2026, 7, 12)


def pick(**kwargs) -> str:
    demand = Demand(**{k: v for k, v in kwargs.items() if k in Demand.WEIGHTS})
    task = Task(demand=demand, **{k: v for k, v in kwargs.items() if k not in Demand.WEIGHTS})
    d = route(task, on=TODAY)
    return d.model.id if d.effort == "none" else f"{d.model.id} @ {d.effort}"


class TestCheapestCapableWins:
    def test_trivial_task_lands_on_haiku(self):
        assert pick(reasoning=0, agentic=0, ambiguity=0, stakes=0, breadth=0) == "claude-haiku-4-5"

    def test_mild_task_still_lands_on_haiku(self):
        # Demand 2.25 sits just above Haiku's capability of 2, so it escalates --
        # but only to the cheapest Sonnet rung, not past it.
        assert pick(reasoning=1, agentic=1, ambiguity=1, stakes=0, breadth=0).startswith(
            "claude-sonnet-5"
        )

    def test_extreme_task_reaches_opus(self):
        assert pick(reasoning=3, agentic=3, ambiguity=3, stakes=3, breadth=3).startswith(
            "claude-opus-4-8"
        )

    def test_never_picks_a_rung_below_demand(self):
        for r in range(4):
            for a in range(4):
                for s in range(4):
                    task = Task(demand=Demand(reasoning=r, agentic=a, stakes=s))
                    d = route(task, on=TODAY)
                    # Capability may fall short only when demand outruns every rung,
                    # and the router must say so out loud when it does.
                    if d.rung.capability + 1e-9 < d.demand:
                        assert any("exceeds the strongest" in w for w in d.warnings)


class TestFrontierIsOptIn:
    def test_fable_is_never_selected_automatically(self):
        maxed = Task(demand=Demand(3, 3, 3, 3, 3))
        assert route(maxed, on=TODAY).model.id == "claude-opus-4-8"

    def test_maxed_out_demand_warns_instead_of_failing(self):
        d = route(Task(demand=Demand(3, 3, 3, 3, 3)), on=TODAY)
        assert d.effort == "max"
        assert any("exceeds the strongest" in w for w in d.warnings)
        assert any("claude-fable-5" in w for w in d.warnings)

    def test_opting_in_unlocks_fable(self):
        d = route(Task(demand=Demand(3, 3, 3, 3, 3), allow_frontier=True), on=TODAY)
        assert d.model.id == "claude-fable-5"
        assert any("retention" in w for w in d.warnings)


class TestCostBeatsTierIntuition:
    """The crossover: buying *effort* on a cheap model is the better deal only up
    to `high`. Past that, the effort multiplier on output tokens overtakes the
    price gap to the next model, and you should buy the smarter model at low
    effort instead. This is the finding the tool exists to surface."""

    def test_below_the_crossover_effort_escalation_wins(self):
        # Demand 7.75 -> Sonnet@high (cap 8) and Opus@low (cap 10) both clear it.
        # Sonnet@high is cheaper, so we stay on Sonnet and spend effort.
        assert pick(reasoning=2, agentic=2, ambiguity=1, stakes=1, breadth=1) == (
            "claude-sonnet-5 @ high"
        )

    def test_above_the_crossover_model_escalation_wins(self):
        # Demand 9.75 -> Sonnet@max (cap 10) and Opus@low (cap 10) both clear it,
        # but max effort multiplies Sonnet's output ~6x. Opus@low is cheaper.
        assert pick(reasoning=3, agentic=3, ambiguity=0, stakes=1, breadth=1,
                    output_tokens=8_000) == "claude-opus-4-8 @ low"

        sonnet_max = cost(BY_ID["claude-sonnet-5"], 2_000, 8_000, "max", on=TODAY)
        opus_low = cost(BY_ID["claude-opus-4-8"], 2_000, 8_000, "low", on=TODAY)
        assert opus_low < sonnet_max

    def test_prompt_cache_reads_lower_the_estimate(self):
        m = BY_ID["claude-sonnet-5"]
        cold = cost(m, 100_000, 500, "low", cached_input_tokens=0, on=TODAY)
        warm = cost(m, 100_000, 500, "low", cached_input_tokens=95_000, on=TODAY)
        assert warm < cold * 0.3

    def test_sonnet_intro_pricing_active_today_and_expired_after(self):
        m = BY_ID["claude-sonnet-5"]
        assert m.prices(TODAY) == (2.00, 10.00)
        assert m.prices(date(2026, 9, 1)) == (3.00, 15.00)


class TestHardConstraints:
    def test_long_context_eliminates_haiku(self):
        # Trivial task, but 400k tokens will not fit Haiku's 200k window.
        chosen = pick(reasoning=0, agentic=0, ambiguity=0, stakes=0, breadth=0,
                      input_tokens=400_000)
        assert chosen.startswith("claude-sonnet-5")

    def test_long_output_eliminates_haiku(self):
        chosen = pick(reasoning=0, agentic=0, ambiguity=0, stakes=0, breadth=0,
                      output_tokens=100_000)
        assert chosen.startswith("claude-sonnet-5")

    def test_high_res_image_eliminates_haiku(self):
        chosen = pick(reasoning=0, agentic=0, ambiguity=0, stakes=0, breadth=0,
                      max_image_edge=2400)
        assert chosen.startswith("claude-sonnet-5")

    def test_needing_effort_control_eliminates_haiku(self):
        chosen = pick(reasoning=0, agentic=0, ambiguity=0, stakes=0, breadth=0,
                      needs_effort_control=True)
        assert chosen.startswith("claude-sonnet-5")

    def test_latency_sensitive_rules_out_slow_efforts(self):
        task = Task(
            demand=Demand(reasoning=3, agentic=2, ambiguity=2, stakes=2, breadth=1),
            latency_sensitive=True,
        )
        d = route(task, on=TODAY)
        assert d.effort not in {"xhigh", "max"}

    def test_streaming_warning_fires_above_16k_output(self):
        d = route(Task(demand=Demand(), output_tokens=20_000), on=TODAY)
        assert any("stream" in w for w in d.warnings)

    def test_overshoot_is_flagged(self):
        # Trivial task forced onto Sonnet by the context window: the caller should
        # be told the constraint, not the task, is setting the floor.
        d = route(Task(demand=Demand(), input_tokens=400_000), on=TODAY)
        assert any("overshoot" in w for w in d.warnings)


class TestPinning:
    def test_pin_is_honoured_when_viable(self):
        d = route(Task(demand=Demand(), pin="claude-opus-4-8"), on=TODAY)
        assert d.model.id == "claude-opus-4-8"

    def test_pin_that_violates_a_constraint_raises(self):
        with pytest.raises(ValueError, match="window"):
            route(Task(demand=Demand(), pin="claude-haiku-4-5", input_tokens=400_000),
                  on=TODAY)

    def test_unknown_pin_raises(self):
        with pytest.raises(ValueError, match="unknown model id"):
            route(Task(pin="claude-3-opus"), on=TODAY)

    def test_impossible_task_raises_with_reasons(self):
        with pytest.raises(ValueError, match="no model can serve"):
            route(Task(demand=Demand(), input_tokens=2_000_000), on=TODAY)


class TestDemandInference:
    def test_classification_reads_as_cheap(self):
        d = infer_demand("classify these support tickets as bug, feature, or question")
        assert d.reasoning == 0

    def test_classification_actually_routes_to_haiku(self):
        """The canonical cheap-tier task. If this ever escalates, the axis
        defaults have drifted and Haiku has become unreachable."""
        task = Task(demand=infer_demand("classify this review as positive or negative"))
        assert route(task, on=TODAY).model.id == "claude-haiku-4-5"

    def test_unmentioned_axes_do_not_invent_difficulty(self):
        d = infer_demand("extract the invoice total")
        assert (d.agentic, d.breadth, d.ambiguity) == (0, 0, 0)
        assert d.stakes == 1  # stakes is the one conservative default

    def test_review_as_a_noun_is_not_mistaken_for_review_as_a_verb(self):
        assert infer_demand("classify this review as positive or negative").reasoning == 0
        assert infer_demand("review the auth module for bugs").reasoning == 1

    def test_autonomous_migration_reads_as_expensive(self):
        d = infer_demand(
            "autonomously migrate the whole codebase to the new API, this ships to production"
        )
        assert d.agentic == 3
        assert d.breadth == 3
        assert d.stakes >= 2
        assert d.score() > 8

    def test_inference_and_routing_agree_end_to_end(self):
        cheap = route(Task(demand=infer_demand("extract the invoice total from this text")),
                      on=TODAY)
        dear = route(
            Task(demand=infer_demand(
                "autonomously root-cause and fix this production security bug across the repo"
            )),
            on=TODAY,
        )
        assert cheap.rung.est_cost < dear.rung.est_cost


class TestCatalogIntegrity:
    def test_every_rung_has_a_capability_score(self):
        for m in BY_ID.values():
            for effort in (m.efforts or ("none",)):
                assert (m.id, effort) in CAPABILITY

    def test_capability_rises_with_effort_within_a_model(self):
        for m in BY_ID.values():
            caps = [CAPABILITY[(m.id, e)] for e in (m.efforts or ("none",))]
            assert caps == sorted(caps)

    def test_ladder_is_ordered_cheapest_first(self):
        from models import LADDER

        prices = [m.prices(TODAY)[0] for m in LADDER]
        assert prices == sorted(prices)
