from __future__ import annotations

import argparse
import json
import math
import tempfile
import time
from pathlib import Path
from statistics import median

from math_research_agent.core.schemas import (
    ClaimVerdict,
    MathDomain,
    StrategyMemoryRecord,
    VerificationLevel,
)
from math_research_agent.memory.embedding import MathNormalizedHashEmbedder
from math_research_agent.memory.schemas import StrategyMemoryQuery
from math_research_agent.memory.sqlite_store import SQLiteStrategyMemory

try:
    import numpy  # noqa: F401

    _NUMPY_ACCELERATION = True
except ImportError:
    _NUMPY_ACCELERATION = False


def _record(index: int) -> StrategyMemoryRecord:
    power = 2 + index % 5
    modulus = 2 + index % 29
    return StrategyMemoryRecord(
        id=f"SM-BENCH-{index:06d}",
        problem_text=(
            f"Prove that n^{power} - n is divisible by {modulus} for every integer n."
        ),
        claim=f"n^{power} - n is divisible by {modulus}",
        domain=MathDomain.NUMBER_THEORY,
        strategy_name=(
            "residue classes" if index % 2 == 0 else "symbolic factorization"
        ),
        strategy_description="Deterministic benchmark strategy record.",
        tools=["symbolic_factorization", "bounded_integer_testing"],
        verification_level=VerificationLevel.SYMBOLIC,
        claim_verdict=ClaimVerdict.SUPPORTED,
        tags=["benchmark", "divisibility", f"mod-{modulus}"],
        metadata={"benchmark_index": index},
    )


def run_benchmark(
    *,
    count: int,
    batch_size: int,
    candidate_limit: int,
    query_repeats: int,
) -> dict[str, object]:
    if count < 1 or batch_size < 1 or query_repeats < 1:
        raise ValueError("count, batch_size, and query_repeats must be positive")
    with tempfile.TemporaryDirectory(prefix="mra-memory-bench-") as temp_dir:
        db_path = Path(temp_dir) / "memory.sqlite3"
        store = SQLiteStrategyMemory(
            str(db_path),
            embedder=MathNormalizedHashEmbedder(dimensions=384),
        )
        started = time.perf_counter()
        for start in range(0, count, batch_size):
            stop = min(count, start + batch_size)
            store.remember_many([_record(index) for index in range(start, stop)])
        insert_ms = (time.perf_counter() - started) * 1000

        query = StrategyMemoryQuery(
            text="k^3 - k is divisible by 6 for every integer k",
            domain=MathDomain.NUMBER_THEORY,
            required_tags=["divisibility"],
            min_verification_level=VerificationLevel.SYMBOLIC,
            candidate_limit=candidate_limit,
            top_k=5,
        )
        search_samples: list[float] = []
        result_count = 0
        for _ in range(query_repeats):
            started = time.perf_counter()
            matches = store.search(query)
            search_samples.append((time.perf_counter() - started) * 1000)
            result_count = len(matches)
        db_size = db_path.stat().st_size
        store.close()

    ordered = sorted(search_samples)
    p95_index = max(0, math.ceil(0.95 * len(ordered)) - 1)
    return {
        "record_count": count,
        "batch_size": batch_size,
        "embedding_dimensions": 384,
        "embedder": "math-normalized-hash-v1",
        "numpy_acceleration": _NUMPY_ACCELERATION,
        "insert_total_ms": round(insert_ms, 3),
        "insert_records_per_second": round(count / (insert_ms / 1000), 3),
        "candidate_limit": candidate_limit,
        "query_repeats": query_repeats,
        "search_median_ms": round(median(search_samples), 3),
        "search_p95_ms": round(ordered[p95_index], 3),
        "search_max_ms": round(max(search_samples), 3),
        "result_count": result_count,
        "sqlite_bytes": db_size,
        "index_semantics": (
            "SQL prefilter plus exact cosine over at most candidate_limit rows; not ANN"
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark fixed-embedding SQLite memory.")
    parser.add_argument("--count", type=int, default=10_000)
    parser.add_argument("--batch-size", type=int, default=500)
    parser.add_argument("--candidate-limit", type=int, default=500)
    parser.add_argument("--query-repeats", type=int, default=20)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    result = run_benchmark(
        count=args.count,
        batch_size=args.batch_size,
        candidate_limit=args.candidate_limit,
        query_repeats=args.query_repeats,
    )
    payload = json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    print(payload, end="")
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(payload, encoding="utf-8")


if __name__ == "__main__":
    main()
