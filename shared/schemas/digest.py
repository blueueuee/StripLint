from __future__ import annotations

import hashlib
import json
from typing import Any

from pydantic import BaseModel


def canonical_json(data: Any) -> str:
    """Return deterministic, sorted-key compact JSON for replayable content digests."""
    if isinstance(data, BaseModel):
        payload = data.model_dump(mode="json")
    else:
        payload = data
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def compute_canonical_digest(data: Any) -> str:
    """Compute SHA-256 hex digest over canonical ordered serialization (Report p. 5)."""
    return hashlib.sha256(canonical_json(data).encode("utf-8")).hexdigest()
