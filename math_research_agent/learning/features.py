from __future__ import annotations

import hashlib
import math
import re


class HashedTextFeatures:
    def __init__(self, dimensions: int = 512) -> None:
        if dimensions < 32:
            raise ValueError("dimensions must be >= 32")
        self.dimensions = dimensions

    def encode(self, text: str) -> list[float]:
        tokens = re.findall(r"[a-zA-Z_]+|\d+|[^\s]", text.lower())
        features = [f"u:{token}" for token in tokens]
        features.extend(
            f"b:{left}|{right}" for left, right in zip(tokens, tokens[1:], strict=False)
        )
        vector = [0.0] * self.dimensions
        for feature in features:
            digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=16).digest()
            index = int.from_bytes(digest[:8], "big") % self.dimensions
            sign = 1.0 if digest[8] & 1 else -1.0
            vector[index] += sign
        norm = math.sqrt(sum(value * value for value in vector))
        if norm > 0:
            vector = [value / norm for value in vector]
        return vector
