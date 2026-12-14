# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""MoE routing-replay rows carried from a prefill engine to its decode engine.

A prefill engine records one routing row per prompt token, ``[prompt_len, layers, topk]``.
The decode engine never runs those tokens forward, so it must receive their rows to report
a request's full ``[total_tokens - 1, layers, topk]`` routing. The rows travel as one opaque
MessagePack ``bin`` value in the smallest integer dtype that holds them: a coordinator that
unpacks the handoff copies the buffer instead of decoding one object per expert ID.
"""

from __future__ import annotations

from typing import Any

import numpy as np

# The dtype the decode engine's per-block routing storage uses (``RoutingMetadata``).
_LOCAL_ROUTING_DTYPE = np.int32


def _smallest_dtype(routing: np.ndarray) -> np.dtype:
    """The narrowest integer dtype that holds every value: unsigned unless one is negative."""
    if not routing.size:
        return np.dtype(np.uint8)
    low, high = int(routing.min()), int(routing.max())
    candidates = (
        (np.uint8, np.uint16, np.uint32, np.uint64)
        if low >= 0
        else (np.int8, np.int16, np.int32, np.int64)
    )
    for dtype in candidates:
        info = np.iinfo(dtype)
        if info.min <= low and high <= info.max:
            return np.dtype(dtype)
    raise OverflowError(f"Handoff routing values [{low}, {high}] exceed 64-bit integers")


def encode_handoff_routing(routing: np.ndarray) -> dict[str, Any]:
    """Pack routing rows for a handoff message.

    Args:
        routing (np.ndarray): Integer expert IDs shaped ``[tokens, layers, topk]``.

    Returns:
        dict[str, Any]: ``shape``, ``dtype`` (a NumPy dtype string with byte order) and
            ``data`` (the row-major buffer as bytes).
    """
    routing = np.asarray(routing)
    if routing.ndim != 3:
        raise ValueError(f"Handoff routing must be [tokens, layers, topk], got {routing.shape}")
    if routing.dtype.kind not in "iu":
        raise TypeError(f"Handoff routing must hold integer expert IDs, got {routing.dtype}")
    compact = np.ascontiguousarray(routing, dtype=_smallest_dtype(routing))
    return {"shape": list(compact.shape), "dtype": compact.dtype.str, "data": compact.tobytes()}


def decode_handoff_routing(encoded: Any) -> np.ndarray:
    """Unpack routing rows from a handoff message into the local storage dtype.

    Args:
        encoded (Any): A value produced by :func:`encode_handoff_routing`, after a
            MessagePack round trip.

    Returns:
        np.ndarray: ``int32`` routing shaped ``[tokens, layers, topk]``.
    """
    if not isinstance(encoded, dict) or set(encoded) != {"shape", "dtype", "data"}:
        raise TypeError("Handoff routing must be a mapping with shape, dtype and data")
    shape, dtype, data = encoded["shape"], encoded["dtype"], encoded["data"]
    if (
        not isinstance(shape, (list, tuple))
        or len(shape) != 3
        or any(type(dim) is not int or dim < 0 for dim in shape)
    ):
        raise ValueError(f"Handoff routing shape must be three non-negative ints, got {shape!r}")
    if not isinstance(dtype, str) or np.dtype(dtype).kind not in "iu":
        raise TypeError(f"Handoff routing dtype must be an integer dtype, got {dtype!r}")
    if not isinstance(data, (bytes, bytearray, memoryview)):
        raise TypeError("Handoff routing data must be bytes")
    dtype = np.dtype(dtype)
    expected_bytes = int(np.prod(shape, dtype=np.int64)) * dtype.itemsize
    if len(data) != expected_bytes:
        raise ValueError(
            f"Handoff routing holds {len(data)} bytes; shape {tuple(shape)} of {dtype} "
            f"needs {expected_bytes}"
        )
    return np.frombuffer(data, dtype=dtype).reshape(shape).astype(_LOCAL_ROUTING_DTYPE)
