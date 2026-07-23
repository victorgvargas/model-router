#!/usr/bin/env python3
"""pick-model -- choose the cheapest Claude model that can still do the job.

    ./cli.py "classify these support tickets as bug/feature/question"
    ./cli.py "refactor the auth module across the repo" --out 20000 --stakes 3
    ./cli.py "summarize this PDF" --in 400000 --json
    ./cli.py "design a new consensus protocol" --llm
"""

from __future__ import annotations

import argparse
import json
import sys

from models import BY_ID, cost
from router import Decision, Demand, Task, infer_demand, route


def _fmt_cost(usd: float) -> str:
    return f"${usd:.4f}" if usd < 1 else f"${usd:,.2f}"


def _render(decision: Decision, task: Task, rationale: str | None) -> str:
    m = decision.model
    lines: list[str] = []

    call = m.id if decision.effort == "none" else f"{m.id}  effort={decision.effort}"
    lines.append(f"→ {call}")
    lines.append(f"  {_fmt_cost(decision.rung.est_cost)} per call (estimated)")
    lines.append("")

    d = task.demand
    axes = " ".join(
        f"{axis}={getattr(d, axis)}" for axis in ("reasoning", "agentic", "stakes", "ambiguity", "breadth")
    )
    lines.append(f"  demand {decision.demand}/15   [{axes}]")
    lines.append(f"  capability {decision.rung.capability}/15   ({m.name})")
    if rationale:
        lines.append(f"  {rationale}")
    lines.append("")

    lines.append("  request config:")
    lines.append(f"    model         {m.id}")
    if m.thinking == "always":
        lines.append("    thinking      (omit -- always on for this model)")
    elif m.thinking == "adaptive":
        lines.append('    thinking      {"type": "adaptive"}')
    else:
        lines.append("    thinking      (not supported on this model)")
    if decision.effort != "none":
        lines.append(f'    output_config {{"effort": "{decision.effort}"}}')
    lines.append(f"    max_tokens    {task.output_tokens:,}")
    lines.append(
        f"    stream        {'required' if task.output_tokens > 16_000 else 'optional'}"
    )

    if decision.alternatives:
        lines.append("")
        lines.append("  next-cheapest viable rungs:")
        for alt in decision.alternatives:
            label = (
                alt.model.id
                if alt.effort == "none"
                else f"{alt.model.id} @ {alt.effort}"
            )
            delta = alt.est_cost - decision.rung.est_cost
            lines.append(
                f"    {label:<34} {_fmt_cost(alt.est_cost):>10}  "
                f"(+{_fmt_cost(delta)})  capability {alt.capability}"
            )

    if decision.warnings:
        lines.append("")
        for w in decision.warnings:
            lines.append(f"  ! {w}")

    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="pick-model",
        description="Choose the cheapest Claude model+effort that can still do the job.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("description", help="what you want the model to do")

    scoring = p.add_argument_group("demand (0-3 each; omit to infer from the description)")
    for axis in ("reasoning", "agentic", "ambiguity", "stakes", "breadth"):
        scoring.add_argument(f"--{axis}", type=int, choices=range(4), metavar="0-3")
    scoring.add_argument(
        "--llm",
        action="store_true",
        help="score the axes with Haiku 4.5 instead of keyword rules (~$0.001, needs the SDK)",
    )

    shape = p.add_argument_group("request shape")
    shape.add_argument("--in", dest="input_tokens", type=int, default=2_000,
                       help="input tokens (default 2000)")
    shape.add_argument("--out", dest="output_tokens", type=int, default=1_000,
                       help="output tokens you expect back (default 1000)")
    shape.add_argument("--cached", dest="cached_input_tokens", type=int, default=0,
                       help="how many input tokens will be prompt-cache reads")

    limits = p.add_argument_group("hard constraints")
    limits.add_argument("--image-edge", type=int, default=0, metavar="PX",
                        help="longest edge of any image you send")
    limits.add_argument("--needs-effort", action="store_true",
                        help="you must be able to dial effort / adaptive thinking")
    limits.add_argument("--latency-sensitive", action="store_true",
                        help="interactive path: rules out xhigh and max effort")
    limits.add_argument("--allow-frontier", action="store_true",
                        help="let the router consider claude-fable-5 (2x Opus pricing, "
                             "30-day data retention, can refuse) -- off by default")
    limits.add_argument("--pin", choices=sorted(BY_ID), metavar="MODEL_ID",
                        help="force a model and check it against the constraints")

    p.add_argument("--json", action="store_true", help="emit the decision as JSON")
    args = p.parse_args(argv)

    rationale: str | None = None
    if args.llm:
        from classify import classify

        demand, rationale = classify(args.description)
    else:
        demand = infer_demand(args.description)

    # Explicit axis flags always win over whatever was inferred.
    for axis in ("reasoning", "agentic", "ambiguity", "stakes", "breadth"):
        override = getattr(args, axis)
        if override is not None:
            setattr(demand, axis, override)

    task = Task(
        description=args.description,
        demand=demand,
        input_tokens=args.input_tokens,
        output_tokens=args.output_tokens,
        cached_input_tokens=args.cached_input_tokens,
        max_image_edge=args.image_edge,
        needs_effort_control=args.needs_effort,
        latency_sensitive=args.latency_sensitive,
        allow_frontier=args.allow_frontier,
        pin=args.pin,
    )

    try:
        decision = route(task)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(
            json.dumps(
                {
                    "model": decision.model.id,
                    "effort": decision.effort,
                    "thinking": decision.model.thinking,
                    "max_tokens": task.output_tokens,
                    "stream": task.output_tokens > 16_000,
                    "estimated_cost_usd": round(decision.rung.est_cost, 6),
                    "demand": decision.demand,
                    "capability": decision.rung.capability,
                    "axes": {
                        a: getattr(demand, a)
                        for a in ("reasoning", "agentic", "ambiguity", "stakes", "breadth")
                    },
                    "rationale": rationale,
                    "warnings": decision.warnings,
                    "alternatives": [
                        {
                            "model": a.model.id,
                            "effort": a.effort,
                            "estimated_cost_usd": round(a.est_cost, 6),
                        }
                        for a in decision.alternatives
                    ],
                },
                indent=2,
            )
        )
    else:
        print(_render(decision, task, rationale))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
