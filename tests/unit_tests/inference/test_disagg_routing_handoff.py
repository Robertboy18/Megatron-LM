# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

"""Prompt routing rows on the handoff path: wire codec and the source coordinator's claim."""

from types import SimpleNamespace

import msgpack
import numpy as np
import pytest

from megatron.core.inference.data_parallel_inference_coordinator.handlers import HANDLERS
from megatron.core.inference.disaggregation.handoff_ownership import (
    HandoffClaimStatus,
    HandoffOwnership,
)
from megatron.core.inference.disaggregation.routing_handoff import (
    decode_handoff_routing,
    encode_handoff_routing,
)
from megatron.core.inference.headers import Headers


def _wire(value):
    """Round-trip a value as the handoff path does."""
    return msgpack.unpackb(msgpack.packb(value, use_bin_type=True), raw=False)


@pytest.mark.parametrize(
    "values, wire_dtype",
    [
        ([0, 7, 255], np.uint8),  # Up to 256 experts: one byte per expert ID.
        ([0, 7, 300], np.uint16),
        ([-1, 0, 7], np.int8),  # Sentinels stay representable.
    ],
)
def test_routing_round_trips_in_the_smallest_dtype(values, wire_dtype):
    routing = np.array(values, dtype=np.int32).reshape(3, 1, 1).repeat(2, axis=2)
    encoded = _wire(encode_handoff_routing(routing))
    assert np.dtype(encoded["dtype"]) == wire_dtype
    assert isinstance(encoded["data"], bytes)
    decoded = decode_handoff_routing(encoded)
    assert decoded.dtype == np.int32
    np.testing.assert_array_equal(decoded, routing)


def test_empty_routing_round_trips():
    decoded = decode_handoff_routing(_wire(encode_handoff_routing(np.zeros((0, 4, 2), np.int64))))
    assert decoded.shape == (0, 4, 2)


@pytest.mark.parametrize(
    "mutate, error",
    [
        (lambda e: e.update(data=e["data"][:-1]), "needs"),
        (lambda e: e.update(shape=[2, 2]), "three non-negative ints"),
        (lambda e: e.update(dtype="<f4"), "integer dtype"),
        (lambda e: e.update(extra=1), "shape, dtype and data"),
    ],
    ids=["truncated", "rank", "float", "unknown-key"],
)
def test_malformed_routing_is_rejected(mutate, error):
    encoded = encode_handoff_routing(np.ones((2, 2, 2), dtype=np.int32))
    mutate(encoded)
    with pytest.raises((TypeError, ValueError), match=error):
        decode_handoff_routing(encoded)


def test_claim_hands_routing_to_the_accepted_claimant_once():
    ownership = HandoffOwnership()
    ownership.offer(7, b"prefill", require_claim=True, routing={"rows": 1})
    assert ownership.claim(7, "decode-a") is HandoffClaimStatus.ACCEPTED
    assert ownership.take_routing(7) == {"rows": 1}
    # The rows are not kept until the source's release.
    assert ownership.take_routing(7) is None
    assert ownership.claim(7, "decode-b") is HandoffClaimStatus.REJECTED
    assert ownership.release(7) == b"prefill"


def _coordinator():
    sent = []
    coordinator = SimpleNamespace(
        instance_id="source",
        known_clients={b"decode"},
        identities_of_data_parallel_ranks={b"prefill"},
        handoff_ownership=HandoffOwnership(),
        is_disaggregated_inference=lambda: False,
        _send_to_client=sent.append,
    )
    return coordinator, sent


def _send(coordinator, identity, message):
    metadata = _wire(message)
    HANDLERS[Headers(metadata[0])](coordinator, identity, metadata, [])


@pytest.mark.parametrize("with_routing", [False, True])
def test_claim_ack_carries_registered_routing(with_routing):
    """A registered offer's rows reach its claimant; a plain offer's ACK is unchanged."""
    coordinator, sent = _coordinator()
    routing = encode_handoff_routing(np.arange(12, dtype=np.int32).reshape(2, 3, 2))
    registration = [Headers.REGISTER_KV.value, 7, True]
    if with_routing:
        registration.append(routing)
    _send(coordinator, b"prefill", registration)

    _send(coordinator, b"decode", [Headers.CLAIM_KV.value, 7, "source", "decode-a"])
    identity, payload = sent.pop()
    assert identity == b"decode"
    ack = _wire(msgpack.unpackb(payload, raw=False))
    accepted = [Headers.CLAIM_KV_ACK.value, 7, "source", HandoffClaimStatus.ACCEPTED.value]
    assert ack == (accepted + [routing] if with_routing else accepted)
    if with_routing:
        np.testing.assert_array_equal(
            decode_handoff_routing(ack[-1]), np.arange(12).reshape(2, 3, 2)
        )

    # A second claimant is rejected and receives no rows.
    _send(coordinator, b"decode", [Headers.CLAIM_KV.value, 7, "source", "decode-b"])
    _, payload = sent.pop()
    assert msgpack.unpackb(payload, raw=False) == [
        Headers.CLAIM_KV_ACK.value,
        7,
        "source",
        HandoffClaimStatus.REJECTED.value,
    ]
