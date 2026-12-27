"""Bounded symbolic conjecture discovery.

Candidates produced here are discovery artifacts, never proof evidence. Exact identities
are rechecked symbolically; numeric coincidences remain explicitly unverified.
"""

from math_research_agent.conjectures.generator import ConjectureGenerator, GeneratorConfig
from math_research_agent.conjectures.schemas import ConjectureCandidate, ConjectureKind

__all__ = [
    "ConjectureCandidate",
    "ConjectureGenerator",
    "ConjectureKind",
    "GeneratorConfig",
]
