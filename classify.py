"""Optional: have Haiku 4.5 score the five demand axes instead of the keyword rules.

Haiku is the router's own routing decision, applied to itself -- scoring five
integers from a task description is exactly the kind of bounded classification
that the cheapest tier handles, and it costs ~$0.001 per call. Structured
outputs guarantee the JSON comes back in shape.

Requires: pip install anthropic, plus credentials (ANTHROPIC_API_KEY, or an
`ant auth login` profile -- the zero-arg client picks either one up).
"""

from __future__ import annotations

import json

from router import Demand

CLASSIFIER_MODEL = "claude-haiku-4-5"

SCHEMA = {
    "type": "object",
    "properties": {
        "reasoning": {
            "type": "integer",
            "enum": [0, 1, 2, 3],
            "description": "0=lookup/reformat, 1=explain or review, "
            "2=design or derive, 3=novel research",
        },
        "agentic": {
            "type": "integer",
            "enum": [0, 1, 2, 3],
            "description": "0=one shot, 1=a few tool calls, 2=multi-step loop, "
            "3=long-horizon autonomous run",
        },
        "ambiguity": {
            "type": "integer",
            "enum": [0, 1, 2, 3],
            "description": "0=fully specified, 3=open-ended, goal must be inferred",
        },
        "stakes": {
            "type": "integer",
            "enum": [0, 1, 2, 3],
            "description": "0=throwaway, 2=ships to production, "
            "3=security/financial/legal/irreversible",
        },
        "breadth": {
            "type": "integer",
            "enum": [0, 1, 2, 3],
            "description": "0=one snippet, 1=a module, 3=whole codebase held in view",
        },
        "rationale": {
            "type": "string",
            "description": "One sentence explaining the two highest scores.",
        },
    },
    "required": [
        "reasoning",
        "agentic",
        "ambiguity",
        "stakes",
        "breadth",
        "rationale",
    ],
    "additionalProperties": False,
}

SYSTEM = """You score how demanding a task is for a language model, on five axes, \
each 0-3. You are not solving the task -- only sizing it.

Score what the task actually requires, not how impressive it sounds. A long task \
that is mechanical scores low on reasoning. A one-sentence task that requires \
inventing an algorithm scores high. When genuinely torn between two levels, take \
the lower one: the caller pays for every point you add."""


def classify(description: str, model: str = CLASSIFIER_MODEL) -> tuple[Demand, str]:
    """Score the demand axes with an LLM. Returns (demand, rationale)."""
    try:
        import anthropic
    except ImportError as exc:  # pragma: no cover - depends on env
        raise ImportError(
            "the --llm classifier needs the Anthropic SDK: pip install anthropic"
        ) from exc

    client = anthropic.Anthropic()
    response = client.messages.create(
        model=model,
        max_tokens=1024,
        system=SYSTEM,
        output_config={"format": {"type": "json_schema", "schema": SCHEMA}},
        messages=[{"role": "user", "content": f"Task:\n{description}"}],
    )

    text = next(b.text for b in response.content if b.type == "text")
    data = json.loads(text)
    rationale = data.pop("rationale", "")
    return Demand(**data), rationale
