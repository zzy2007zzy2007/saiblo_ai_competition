"""Small helpers shared by the opt-in C002 same-state branch hook and collector."""
from __future__ import annotations

import hashlib


def state_fingerprint(state) -> tuple[str, int]:
    """Hash the official serialized state together with the C++ engine RNG state."""
    from match_via_sdk import state_to_text

    text = state_to_text(state)
    rng_state = int(state._g.rng_state_now())
    digest = hashlib.sha256((text + f"\nrng={rng_state}").encode("utf-8")).hexdigest()
    return digest, rng_state


def operation_triples(ops) -> list[list[int]]:
    return [[int(op.op_type), int(op.arg0), int(op.arg1)] for op in ops]
