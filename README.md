# pick-model

Picks the cheapest Claude model that can still do the job, and tells you why.

```
$ ./cli.py "classify these support tickets as bug, feature, or question"
→ claude-haiku-4-5
  $0.0070 per call (estimated)

  demand 1.0/15   [reasoning=0 agentic=0 stakes=1 ambiguity=0 breadth=0]
  capability 2/15   (Claude Haiku 4.5)
```

## The idea

A model and an effort level are not separate decisions. Both buy capability and
both cost money, so this tool puts them on **one ladder** — every
`(model, effort)` pair is a rung. It drops the rungs that break a hard
constraint, keeps the rungs strong enough for the task, and returns the cheapest
survivor.

Sorting rungs by cost rather than by tier is what makes the answers interesting.
The headline finding:

> **Buying *effort* on a cheaper model is the better deal only up to `high`.**
> Past that, the effort multiplier on output tokens overtakes the price gap to
> the next model, and a **low-effort call on the smarter model is cheaper** than
> a max-effort call on the weaker one.

Sonnet 5 at `max` and Opus 4.8 at `low` score about the same on capability, but
on an output-heavy request Opus-low costs roughly half as much. "Use the cheap
model and think harder" stops being the frugal choice sooner than people expect.

## Usage

```bash
./cli.py "<what you want the model to do>" [options]
```

Demand is inferred from the description by keyword rules (free, instant, crude).
Override any axis, or hand the scoring to Haiku:

```bash
./cli.py "refactor the auth module" --stakes 3 --breadth 2   # override axes
./cli.py "design a new scheduler" --llm                      # Haiku scores it (~$0.001)
./cli.py "summarize this doc" --in 400000 --out 2000         # request shape
./cli.py "chat reply" --latency-sensitive                    # rules out xhigh/max
./cli.py "extract fields" --json                             # machine-readable
```

`--llm` is the router applied to itself: scoring five integers from a
description is bounded classification, which is exactly what the cheapest tier
is for. It needs `pip install anthropic` and credentials (`ANTHROPIC_API_KEY`,
or an `ant auth login` profile — the zero-arg client picks up either).

### The five demand axes (0–3 each)

| Axis | 0 | 3 |
|---|---|---|
| `reasoning` | lookup, reformat | novel research |
| `agentic` | one shot | long-horizon autonomous run |
| `stakes` | throwaway | security / financial / irreversible |
| `ambiguity` | fully specified | goal must be inferred |
| `breadth` | one snippet | whole codebase in view |

Weighted into a 0–15 demand score, compared against the capability of each rung.

### Hard constraints

These eliminate rungs outright, because violating one means the call fails or
silently degrades — no saving justifies it.

- **Context window** — >200K tokens rules out Haiku
- **Output cap** — >64K output rules out Haiku
- **Image resolution** — >1568px on the long edge rules out Haiku
- **Effort control** — Haiku has no effort parameter and no adaptive thinking
- **Latency** — `--latency-sensitive` rules out `xhigh` and `max`

When a constraint (rather than task difficulty) forces the escalation, the tool
says so, so you can see you're paying for headroom you didn't ask for.

## Fable 5 is opt-in

The frontier tier is **never selected automatically**, even for a maxed-out
task. It costs 2× Opus, requires 30-day data retention, and can return
`stop_reason: "refusal"`. When demand exceeds every available rung, the tool
returns Opus at `max` and tells you Fable exists — it doesn't quietly double
your bill. Pass `--allow-frontier` to put it on the ladder.

## What to trust and what to calibrate

Trust these — they come from the published model catalog:

- Model IDs, prices, context windows, output caps, image limits, effort support

Calibrate these — they are **judgement calls encoded in two tables**, not
measurements:

- `CAPABILITY` in `router.py` — how strong each rung is on the 0–15 scale
- `EFFORT_TOKEN_MULTIPLIER` in `models.py` — how much effort inflates output
  tokens (thinking bills as output). These are field heuristics. The
  effort-vs-model crossover above moves if you change them.

Point both at your own evals and real billing data before treating any dollar
figure as more than a comparison.

The keyword inference is genuinely crude — it can't tell "classify this
**review**" (a noun) from "**review** the auth module" (a verb) without a
hand-written gate, and there will be other collisions like it. That fragility is
why `--llm` exists.

Prices as of 2026-07-12; Sonnet 5's introductory $2/$10 rate is applied through
2026-08-31 and reverts to $3/$15 after. Re-check `models.py` against the Models
API when a new model ships.

## Files

| | |
|---|---|
| `models.py` | model catalog, pricing, cost estimator |
| `router.py` | the ladder, constraints, scoring, keyword inference |
| `classify.py` | optional Haiku-based demand scorer |
| `cli.py` | command line entry point |
| `test_router.py` | 31 tests — `python3 -m pytest test_router.py -q` |
