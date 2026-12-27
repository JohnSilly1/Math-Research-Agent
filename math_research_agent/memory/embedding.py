from __future__ import annotations

import hashlib
import math
import re
import struct
from collections.abc import Callable, Sequence
from typing import Protocol

try:  # Optional acceleration; the package does not require NumPy.
    import numpy as _np  # type: ignore
except ImportError:  # pragma: no cover - exercised in minimal installations
    _np = None


class EmbeddingProvider(Protocol):
    @property
    def dimensions(self) -> int:
        """Return the fixed output dimension."""

    @property
    def model_id(self) -> str:
        """Return a stable identifier for persistence and diagnostics."""

    def embed(self, text: str) -> list[float]:
        """Return a fixed-size vector for text."""


class BatchEmbeddingProvider(EmbeddingProvider, Protocol):
    def embed_many(self, texts: Sequence[str]) -> list[list[float]]:
        """Return one fixed-size vector per input text."""


class CallableEmbeddingProvider:
    """Adapter for an externally supplied ``embed_fn(text) -> vector`` callable."""

    def __init__(
        self,
        embed_fn: Callable[[str], Sequence[float]],
        *,
        dimensions: int,
        model_id: str = "external-callable",
        embed_many_fn: Callable[[Sequence[str]], Sequence[Sequence[float]]] | None = None,
    ) -> None:
        if dimensions < 1:
            raise ValueError("dimensions must be >= 1")
        self._embed_fn = embed_fn
        self._dimensions = dimensions
        self._model_id = model_id
        self._embed_many_fn = embed_many_fn

    @property
    def dimensions(self) -> int:
        return self._dimensions

    @property
    def model_id(self) -> str:
        return self._model_id

    def embed(self, text: str) -> list[float]:
        vector = [float(value) for value in self._embed_fn(text)]
        if len(vector) != self.dimensions:
            raise ValueError(
                f"Embedding dimension mismatch: expected {self.dimensions}, got {len(vector)}."
            )
        return _normalize(vector)

    def embed_many(self, texts: Sequence[str]) -> list[list[float]]:
        if self._embed_many_fn is None:
            return [self.embed(text) for text in texts]
        vectors = [[float(value) for value in vector] for vector in self._embed_many_fn(texts)]
        if len(vectors) != len(texts):
            raise ValueError("Batch embedder returned the wrong number of vectors.")
        for vector in vectors:
            if len(vector) != self.dimensions:
                raise ValueError(
                    f"Embedding dimension mismatch: expected {self.dimensions}, got {len(vector)}."
                )
        return [_normalize(vector) for vector in vectors]


class MathNormalizedHashEmbedder:
    """
    Dependency-free fixed embedder used only as a deterministic fallback.

    It canonicalizes local mathematical identifiers before stable feature hashing, so
    alpha-equivalent text such as ``n^3-n`` and ``k^3-k`` stays close. It is not presented
    as a semantic model; production deployments should inject a sentence-transformer or a
    math-aware embedder through :class:`EmbeddingProvider`.
    """

    _identifier = re.compile(r"\b[A-Za-z][A-Za-z0-9_]*\b")
    _token = re.compile(r"[a-z_]+|\d+|\^|\*|/|\+|-|=|<=|>=|<|>|%|\(|\)")
    _reserved = {
        "all",
        "and",
        "are",
        "by",
        "divides",
        "divisible",
        "every",
        "exists",
        "for",
        "from",
        "if",
        "integer",
        "integers",
        "is",
        "mod",
        "number",
        "numbers",
        "odd",
        "prime",
        "prove",
        "real",
        "then",
        "that",
        "the",
        "where",
        "with",
        "sin",
        "cos",
        "tan",
        "log",
        "exp",
        "sqrt",
        "gcd",
        "lcm",
    }

    def __init__(self, dimensions: int = 384) -> None:
        if dimensions < 32:
            raise ValueError("dimensions must be >= 32")
        self._dimensions = dimensions

    @property
    def dimensions(self) -> int:
        return self._dimensions

    @property
    def model_id(self) -> str:
        return f"math-normalized-hash-v1:{self.dimensions}"

    def canonicalize(self, text: str) -> str:
        normalized = (
            text.lower()
            .replace("³", "^3")
            .replace("²", "^2")
            .replace("−", "-")
            .replace("–", "-")
            .replace("×", "*")
        )
        variable_map: dict[str, str] = {}

        def replace_identifier(match: re.Match[str]) -> str:
            token = match.group(0)
            if token in self._reserved or len(token) > 2:
                return token
            if token not in variable_map:
                variable_map[token] = f"var{len(variable_map)}"
            return variable_map[token]

        normalized = self._identifier.sub(replace_identifier, normalized)
        normalized = re.sub(r"\s+", " ", normalized).strip()
        return normalized

    def embed(self, text: str) -> list[float]:
        canonical = self.canonicalize(text)
        tokens = self._token.findall(canonical)
        features: list[str] = [f"u:{token}" for token in tokens]
        features.extend(
            f"b:{left}|{right}" for left, right in zip(tokens, tokens[1:], strict=False)
        )
        compact = "".join(canonical.split())
        features.extend(
            f"c3:{compact[index:index + 3]}"
            for index in range(max(0, len(compact) - 2))
        )
        vector = [0.0] * self.dimensions
        for feature in features:
            digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=16).digest()
            index = int.from_bytes(digest[:8], "big") % self.dimensions
            sign = 1.0 if digest[8] & 1 else -1.0
            vector[index] += sign
        return _normalize(vector)

    def embed_many(self, texts: Sequence[str]) -> list[list[float]]:
        return [self.embed(text) for text in texts]


class SentenceTransformerEmbedder:
    """Lazy optional adapter; importing this module never requires sentence-transformers."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        *,
        normalize_embeddings: bool = True,
    ) -> None:
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError(
                "sentence-transformers is not installed; inject another EmbeddingProvider "
                "or install the optional memory dependency."
            ) from exc
        self._model = SentenceTransformer(model_name)
        dimension = self._model.get_sentence_embedding_dimension()
        if dimension is None:
            raise RuntimeError("The selected sentence-transformer did not expose a dimension.")
        self._dimensions = int(dimension)
        self._model_id = model_name
        self._normalize_embeddings = normalize_embeddings

    @property
    def dimensions(self) -> int:
        return self._dimensions

    @property
    def model_id(self) -> str:
        return self._model_id

    def embed(self, text: str) -> list[float]:
        vector = self._model.encode(
            text,
            normalize_embeddings=self._normalize_embeddings,
            convert_to_numpy=True,
        )
        values = [float(value) for value in vector.tolist()]
        return _normalize(values) if not self._normalize_embeddings else values

    def embed_many(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        matrix = self._model.encode(
            list(texts),
            normalize_embeddings=self._normalize_embeddings,
            convert_to_numpy=True,
        )
        vectors = [[float(value) for value in row.tolist()] for row in matrix]
        if not self._normalize_embeddings:
            vectors = [_normalize(vector) for vector in vectors]
        return vectors


def embed_many(provider: EmbeddingProvider, texts: Sequence[str]) -> list[list[float]]:
    """Use a native batch API when available, otherwise preserve compatibility."""
    method = getattr(provider, "embed_many", None)
    if callable(method):
        vectors = method(texts)
    else:
        vectors = [provider.embed(text) for text in texts]
    if len(vectors) != len(texts):
        raise ValueError("Embedder returned the wrong number of vectors.")
    for vector in vectors:
        if len(vector) != provider.dimensions:
            raise ValueError("Embedder returned an unexpected vector dimension.")
    return vectors


def build_embedding_provider(
    backend: str,
    *,
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    dimensions: int = 384,
) -> EmbeddingProvider:
    if backend == "hash":
        return MathNormalizedHashEmbedder(dimensions=dimensions)
    if backend == "sentence-transformer":
        return SentenceTransformerEmbedder(model_name=model_name)
    raise ValueError(f"Unknown embedding backend: {backend!r}.")


def cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right):
        raise ValueError("Embedding dimensions differ.")
    return float(sum(a * b for a, b in zip(left, right, strict=True)))


def cosine_similarities_float32_blobs(
    query: Sequence[float],
    blobs: Sequence[bytes],
    *,
    dimensions: int,
) -> list[float]:
    """Score normalized float32 BLOBs, using one NumPy matrix multiply when available."""
    if not blobs:
        return []
    if len(query) != dimensions:
        raise ValueError("Embedding dimensions differ.")
    expected_bytes = dimensions * 4
    if any(len(blob) != expected_bytes for blob in blobs):
        raise ValueError("Stored embedding BLOB has an unexpected size.")
    if _np is not None:
        matrix = _np.frombuffer(b"".join(blobs), dtype="<f4").reshape(
            len(blobs), dimensions
        )
        query_vector = _np.asarray(query, dtype=_np.float32)
        return [float(value) for value in matrix @ query_vector]
    return [
        cosine_similarity(
            query,
            struct.unpack(f"<{dimensions}f", blob),
        )
        for blob in blobs
    ]


def _normalize(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(value * value for value in vector))
    if norm == 0.0:
        return vector
    return [value / norm for value in vector]
