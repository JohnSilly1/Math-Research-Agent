from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from math_research_agent.learning.linear_models import LinearPolicyModel, LinearValueModel
from math_research_agent.learning.traces import load_proof_transitions


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train dependency-free CPU policy/value baselines from audit traces."
    )
    parser.add_argument("audit_jsonl", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("models"))
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--dimensions", type=int, default=512)
    parser.add_argument("--discount", type=float, default=0.99)
    parser.add_argument(
        "--allow-evaluation-data",
        action="store_true",
        help=(
            "Explicitly allow proof transitions marked training_eligible=false. "
            "Off by default to quarantine development/held-out benchmark traces."
        ),
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    transitions = load_proof_transitions(
        args.audit_jsonl,
        discount=args.discount,
        allow_evaluation_data=args.allow_evaluation_data,
    )
    if not transitions:
        raise SystemExit("No proof_search_transition events were found.")
    actions = sorted({transition.action for transition in transitions})
    value = LinearValueModel(args.dimensions)
    policy = LinearPolicyModel(actions, args.dimensions)
    value_metrics = value.train(transitions, epochs=args.epochs)
    policy_metrics = policy.train(transitions, epochs=args.epochs)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    value.save(args.output_dir / "value_model.json")
    policy.save(args.output_dir / "policy_model.json")
    print(
        json.dumps(
            {
                "transitions": len(transitions),
                "actions": actions,
                "value": asdict(value_metrics),
                "policy": asdict(policy_metrics),
                "output_dir": str(args.output_dir),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
