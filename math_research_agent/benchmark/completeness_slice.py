from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Iterable

from pydantic import Field

from math_research_agent.benchmark.development_registry import DEVELOPMENT_PROBLEM_TEXTS
from math_research_agent.benchmark.runner import load_benchmark_jsonl
from math_research_agent.benchmark.schemas import BenchmarkCase
from math_research_agent.core.schemas import StrictBaseModel


_ALLOWED_EXTERNAL_SOURCES = {"miniF2F", "PutnamBench"}
_COMPLETENESS_TAGS = {"completeness", "find_all", "classify", "classification"}
_HELD_OUT_SPLITS = {"test", "validation", "heldout", "holdout"}


class AuthoritativeCompletenessRecord(StrictBaseModel):
    source: str = Field(min_length=1)
    upstream_id: str = Field(min_length=1)
    split: str = Field(min_length=1)
    source_problem_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class HeldOutCompletenessValidation(StrictBaseModel):
    valid: bool
    manifest_valid: bool
    provenance_verified: bool
    trust_ready: bool
    case_count: int = Field(ge=0)
    source_counts: dict[str, int] = Field(default_factory=dict)
    duplicate_problem_digests: list[str] = Field(default_factory=list)
    duplicate_upstream_ids: list[str] = Field(default_factory=list)
    overlap_problem_digests: list[str] = Field(default_factory=list)
    near_overlap_case_ids: list[str] = Field(default_factory=list)
    unverified_provenance_case_ids: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


def normalize_problem_text(problem_text: str) -> str:
    normalized = problem_text.lower()
    for token in ("\\left", "\\right", "\\,", "\\!", "$", "\\(", "\\)", "\\[", "\\]"):
        normalized = normalized.replace(token, "")
    normalized = re.sub(r"\s+", " ", normalized).strip()
    normalized = re.sub(r"\s*([=+\-*/^<>(){},:;])\s*", r"\1", normalized)
    return normalized


def problem_digest(problem_text: str) -> str:
    normalized = normalize_problem_text(problem_text)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def _five_gram_signature(problem_text: str) -> set[tuple[str, ...]]:
    normalized = normalize_problem_text(problem_text)
    tokens = re.findall(r"\\[a-z]+|[a-z0-9_]+|[^\s]", normalized)
    if len(tokens) < 5:
        return set()
    return {tuple(tokens[index : index + 5]) for index in range(len(tokens) - 4)}


def _near_duplicate(left: str, right: str, *, threshold: float = 0.90) -> bool:
    left_sig = _five_gram_signature(left)
    right_sig = _five_gram_signature(right)
    if len(left_sig) < 8 or len(right_sig) < 8:
        return False
    union = left_sig | right_sig
    if not union:
        return False
    return len(left_sig & right_sig) / len(union) >= threshold


def validate_heldout_completeness_slice(
    cases: Iterable[BenchmarkCase],
    *,
    known_problem_texts: Iterable[str] = (),
    authoritative_index: Iterable[AuthoritativeCompletenessRecord] | None = None,
    minimum_cases: int = 1,
    require_authoritative_provenance: bool = True,
) -> HeldOutCompletenessValidation:
    """Validate that an external completeness slice is actually held out.

    The validator deliberately requires provenance and a non-training split. It does not infer
    that an arbitrary local JSONL file is miniF2F/PutnamBench just because the problems look
    similar. This prevents the closure benchmark from silently collapsing back to the three IMO
    canaries used during development.
    """

    materialized = list(cases)
    errors: list[str] = []
    source_counts: dict[str, int] = {}
    seen: set[str] = set()
    duplicates: set[str] = set()
    # Built-in development problems are always part of the anti-leakage boundary.  Callers may
    # add more local/training problems, but cannot accidentally omit the packaged regression set.
    known_materialized = list(dict.fromkeys([*DEVELOPMENT_PROBLEM_TEXTS, *known_problem_texts]))
    known = {problem_digest(text) for text in known_materialized}
    overlap: set[str] = set()
    near_overlap_case_ids: set[str] = set()
    duplicate_upstream_ids: set[str] = set()
    unverified_provenance_case_ids: set[str] = set()
    seen_upstream_ids: set[tuple[str, str]] = set()
    authoritative_records = list(authoritative_index or [])
    authoritative_keys = [
        (record.source, record.upstream_id) for record in authoritative_records
    ]
    authoritative = {
        (record.source, record.upstream_id): record
        for record in authoritative_records
    }
    structural_errors: list[str] = []
    provenance_errors: list[str] = []
    if len(authoritative_keys) != len(set(authoritative_keys)):
        provenance_errors.append(
            "authoritative source index contains duplicate source/upstream ids"
        )

    if len(materialized) < minimum_cases:
        errors.append(
            f"held-out completeness slice has {len(materialized)} cases; minimum is {minimum_cases}"
        )

    for case in materialized:
        source_counts[case.source] = source_counts.get(case.source, 0) + 1
        digest = problem_digest(case.problem_text)
        if digest in seen:
            duplicates.add(digest)
        seen.add(digest)
        if digest in known:
            overlap.add(digest)
        elif any(_near_duplicate(case.problem_text, known_text) for known_text in known_materialized):
            near_overlap_case_ids.add(case.id)

        if case.source not in _ALLOWED_EXTERNAL_SOURCES:
            errors.append(
                f"case {case.id!r}: source must be miniF2F or PutnamBench, got {case.source!r}"
            )
        if case.split.lower() not in _HELD_OUT_SPLITS:
            errors.append(
                f"case {case.id!r}: split {case.split!r} is not an accepted held-out split"
            )
        if case.metadata.get("training_eligible") is not False:
            errors.append(
                f"case {case.id!r}: metadata.training_eligible must be explicitly false"
            )
        tags = {str(tag).lower() for tag in case.tags}
        if not tags & _COMPLETENESS_TAGS:
            errors.append(
                f"case {case.id!r}: missing a completeness/find_all/classify tag"
            )
        upstream_id = case.metadata.get("upstream_id")
        if not isinstance(upstream_id, str) or not upstream_id.strip():
            errors.append(f"case {case.id!r}: metadata.upstream_id is required")
            upstream_key = None
        else:
            upstream_key = (case.source, upstream_id.strip())
            if upstream_key in seen_upstream_ids:
                duplicate_upstream_ids.add(f"{case.source}:{upstream_id.strip()}")
            seen_upstream_ids.add(upstream_key)
        provenance_sha = case.metadata.get("source_problem_sha256")
        if provenance_sha != digest:
            errors.append(
                f"case {case.id!r}: source_problem_sha256 does not match normalized problem text"
            )

        if require_authoritative_provenance:
            record = authoritative.get(upstream_key) if upstream_key is not None else None
            if record is None:
                unverified_provenance_case_ids.add(case.id)
                provenance_errors.append(
                    f"case {case.id!r}: upstream id/hash was not found in the authoritative source index"
                )
            elif (
                record.source_problem_sha256 != digest
                or record.split.lower() != case.split.lower()
            ):
                unverified_provenance_case_ids.add(case.id)
                provenance_errors.append(
                    f"case {case.id!r}: authoritative source index disagrees with problem hash or split"
                )

    if duplicates:
        errors.append(f"duplicate problems in held-out slice: {len(duplicates)}")
    if duplicate_upstream_ids:
        errors.append(f"duplicate upstream ids in held-out slice: {len(duplicate_upstream_ids)}")
    if overlap:
        errors.append(f"held-out slice overlaps development problems: {len(overlap)}")
    if near_overlap_case_ids:
        errors.append(
            "held-out slice contains near-duplicates of development problems: "
            f"{len(near_overlap_case_ids)}"
        )

    structural_errors = list(errors)
    all_errors = [*structural_errors, *provenance_errors]
    manifest_valid = not structural_errors
    provenance_verified = (not require_authoritative_provenance) or not provenance_errors
    trust_ready = manifest_valid and provenance_verified
    return HeldOutCompletenessValidation(
        valid=trust_ready,
        manifest_valid=manifest_valid,
        provenance_verified=provenance_verified,
        trust_ready=trust_ready,
        case_count=len(materialized),
        source_counts=source_counts,
        duplicate_problem_digests=sorted(duplicates),
        duplicate_upstream_ids=sorted(duplicate_upstream_ids),
        overlap_problem_digests=sorted(overlap),
        near_overlap_case_ids=sorted(near_overlap_case_ids),
        unverified_provenance_case_ids=sorted(unverified_provenance_case_ids),
        errors=all_errors,
    )


def load_and_validate_heldout_completeness_manifest(
    manifest_path: str | Path,
    *,
    known_problem_texts: Iterable[str] = (),
    authoritative_index: Iterable[AuthoritativeCompletenessRecord] | None = None,
    minimum_cases: int = 1,
    require_authoritative_provenance: bool = True,
) -> tuple[list[BenchmarkCase], HeldOutCompletenessValidation]:
    cases = load_benchmark_jsonl(manifest_path)
    validation = validate_heldout_completeness_slice(
        cases,
        known_problem_texts=known_problem_texts,
        authoritative_index=authoritative_index,
        minimum_cases=minimum_cases,
        require_authoritative_provenance=require_authoritative_provenance,
    )
    return cases, validation


def load_authoritative_completeness_index(
    path: str | Path,
) -> list[AuthoritativeCompletenessRecord]:
    records: list[AuthoritativeCompletenessRecord] = []
    for line_number, line in enumerate(Path(path).read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        try:
            records.append(AuthoritativeCompletenessRecord.model_validate_json(line))
        except Exception as exc:
            raise ValueError(f"Invalid authoritative completeness index at line {line_number}.") from exc
    keys = [(record.source, record.upstream_id) for record in records]
    if len(keys) != len(set(keys)):
        raise ValueError("Authoritative completeness index contains duplicate source/upstream ids.")
    return records


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="Validate a held-out miniF2F/PutnamBench completeness slice."
    )
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--known-manifest", action="append", type=Path, default=[])
    parser.add_argument(
        "--authoritative-index",
        type=Path,
        help=(
            "JSONL index exported from the authoritative miniF2F/PutnamBench source. "
            "Without it, external-generalization trust is intentionally not established."
        ),
    )
    parser.add_argument(
        "--manifest-only",
        action="store_true",
        help="Validate manifest shape/anti-overlap without claiming authoritative provenance.",
    )
    parser.add_argument("--minimum-cases", type=int, default=10)
    args = parser.parse_args()

    known_texts: list[str] = []
    for path in args.known_manifest:
        known_texts.extend(case.problem_text for case in load_benchmark_jsonl(path))

    authoritative = (
        load_authoritative_completeness_index(args.authoritative_index)
        if args.authoritative_index is not None
        else None
    )
    _, validation = load_and_validate_heldout_completeness_manifest(
        args.manifest,
        known_problem_texts=known_texts,
        authoritative_index=authoritative,
        minimum_cases=args.minimum_cases,
        require_authoritative_provenance=not args.manifest_only,
    )
    print(json.dumps(validation.model_dump(mode="json"), ensure_ascii=False, indent=2))
    if not validation.valid:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
