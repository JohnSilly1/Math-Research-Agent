from __future__ import annotations

import json

from math_research_agent.conjectures.schemas import (
    ConjectureCandidate,
    ConjectureInterpretation,
)
from math_research_agent.llm.provider import LLMProvider


async def interpret_candidate(
    provider: LLMProvider,
    candidate: ConjectureCandidate,
) -> ConjectureInterpretation:
    """Ask an LLM for literature-style interpretation, never verification."""

    prompt = json.dumps(
        {
            "protocol": "math-research-agent/conjecture-interpretation-v1",
            "task": "interpret_discovery_candidate_without_assigning_truth_or_novelty",
            "candidate": candidate.model_dump(mode="json"),
            "constraints": [
                "Do not call the candidate novel without an external literature review.",
                "Do not upgrade numeric coincidence to an identity.",
                "Do not assign FORMAL or SYMBOLIC verification levels.",
                "List independent checks required before publication-quality use.",
            ],
            "output_schema": ConjectureInterpretation.model_json_schema(),
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    return await provider.complete_json(prompt, ConjectureInterpretation)
