# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Shared inputs and module call boundaries."""

from dataclasses import FrozenInstanceError, replace
from inspect import Parameter, signature
from types import SimpleNamespace
from typing import get_args, get_type_hints

import pytest
import torch
from torch import nn
from torch.utils._pytree import tree_flatten, tree_unflatten

from megatron.core.models.hybrid.hybrid_block import HybridStack
from megatron.core.models.hybrid.layers.hybrid_hyper_connection import HyperConnectionHybridLayer
from megatron.core.models.hybrid.shortcut_block import ShortcutMoEBlock
from megatron.core.recompute import (
    _pack_checkpoint_inputs,
    _unpack_checkpoint_inputs,
    checkpointed_forward,
)
from megatron.core.ssm.gated_delta_net.common import _GDNBase
from megatron.core.ssm.gated_delta_product import GatedDeltaProductMixer
from megatron.core.ssm.mamba_layer import MambaLayer
from megatron.core.ssm.mamba_mixer import MambaMixer
from megatron.core.transformer.attention import SelfAttention
from megatron.core.transformer.identity_op import IdentityOp
from megatron.core.transformer.layer_interface import (
    AuxInputs,
    CPLayoutInputs,
    LayerInterface,
    LayerOutput,
    RecomputeInputs,
    RotaryInputs,
    pack_layer_kwargs,
)
from megatron.core.transformer.mlp import MLP
from megatron.core.transformer.module import TwoStageAttentionLayer
from megatron.core.transformer.moe.moe_layer import MoELayer
from megatron.core.transformer.moe.shared_experts import SharedExpertMLP
from megatron.core.transformer.multi_token_prediction import (
    MultiTokenPredictionBlock,
    MultiTokenPredictionLayer,
)
from megatron.core.transformer.transformer_layer import TransformerLayer


@pytest.mark.parametrize(
    "layer_type",
    [
        SelfAttention,
        IdentityOp,
        MLP,
        MoELayer,
        SharedExpertMLP,
        TransformerLayer,
        MambaLayer,
        MambaMixer,
        _GDNBase,
        GatedDeltaProductMixer,
        HybridStack,
        HyperConnectionHybridLayer,
        ShortcutMoEBlock,
        MultiTokenPredictionBlock,
        MultiTokenPredictionLayer,
    ],
)
def test_builtin_forward_interface_contract(layer_type):
    assert LayerInterface in layer_type.__mro__
    _assert_layer_signature(layer_type.forward_interface)
    if layer_type.forward_interface is LayerInterface.forward_interface:
        _assert_layer_signature(layer_type.forward)
    if issubclass(layer_type, TwoStageAttentionLayer) and (
        layer_type.forward_interface is TwoStageAttentionLayer.forward_interface
        or layer_type.core_interface is TwoStageAttentionLayer.core_interface
    ):
        assert layer_type._call_with_aux_inputs is not TwoStageAttentionLayer._call_with_aux_inputs


def _assert_layer_signature(method):
    params = signature(method).parameters
    assert tuple(params) == ("self", "hidden_states", "aux_inputs")
    assert all(param.kind == Parameter.POSITIONAL_OR_KEYWORD for param in params.values())
    hints = get_type_hints(method)
    hidden_type = hints["hidden_states"]
    assert hidden_type is torch.Tensor or torch.Tensor in get_args(hidden_type)
    assert hints["aux_inputs"] is AuxInputs
    assert hints["return"] == LayerOutput


def test_aux_inputs_schema_and_replay():
    rope = torch.ones(1)
    inputs = AuxInputs(rotary=RotaryInputs(pos_emb=(None, rope)))
    with pytest.raises(FrozenInstanceError):
        inputs.rotary.pos_emb = None
    with pytest.raises(TypeError, match="pos_embedding"):
        RotaryInputs(pos_embedding=rope)
    variant = replace(inputs, padding_mask=rope)
    assert inputs.padding_mask is None
    leaves, spec = tree_flatten(variant)
    restored = tree_unflatten(leaves, spec)
    assert restored.rotary.pos_emb[1] is rope
    assert restored.padding_mask is rope


def test_flat_rotary_overrides_preserve_other_inputs():
    cos, sin, mask = torch.rand(3)
    original = RotaryInputs(cos=cos, sin=sin)
    kwargs = {"rotary_pos_cos": None, "attention_mask": mask}
    inputs = AuxInputs(**pack_layer_kwargs(kwargs, AuxInputs(rotary=original)))
    assert inputs.rotary.cos is None and inputs.rotary.sin is sin
    assert original.cos is cos and inputs.attention_mask is mask
    assert "rotary_pos_cos" in kwargs
    with pytest.raises(TypeError, match="either rotary or flat"):
        pack_layer_kwargs(dict(kwargs, rotary=original))


def test_flat_layout_and_recompute_overrides_preserve_the_plan():
    plan, context, manager = object(), object(), object()
    base = AuxInputs(
        cp_layout=CPLayoutInputs(plan=plan),
        recompute=RecomputeInputs(residual_stream_plan=(context,), mhc_manager=manager),
    )
    mask = torch.ones(2)
    fields = pack_layer_kwargs(
        {"padding_mask_by_layout": {"contiguous": mask}, "mhc_recompute_manager": None}, base
    )
    updated = replace(base, **fields)
    leaves, spec = tree_flatten(updated)
    replayed = tree_unflatten(leaves, spec)
    assert replayed.cp_layout.plan is plan
    assert replayed.cp_layout.padding_mask_by_layout["contiguous"] is mask
    assert replayed.recompute.residual_stream_plan == (context,)
    assert replayed.recompute.mhc_manager is None and base.recompute.mhc_manager is manager


def test_attention_interface_calls_forward_with_hooks():
    class Attention(SelfAttention):
        def forward(self, hidden_states, *, rotary_pos_cos_sin, **kwargs):
            assert kwargs["attention_mask"] is mask
            return hidden_states * rotary_pos_cos_sin, bias

    layer = Attention.__new__(Attention)
    nn.Module.__init__(layer)
    assert isinstance(layer, LayerInterface)
    events = []
    layer.register_forward_pre_hook(lambda *args: events.append("pre"))
    layer.register_forward_hook(lambda *args: events.append("post"))
    hidden = torch.ones(2, requires_grad=True)
    rope, mask, bias = torch.full((2,), 3.0), object(), torch.ones(2, requires_grad=True)
    inputs = AuxInputs(
        attention_mask=mask, rotary=RotaryInputs(cos_sin=rope), input_ids=torch.arange(2)
    )
    output, aux = layer.forward_interface(hidden, inputs)
    assert events == ["pre", "post"] and aux.bias is bias
    (output + aux.bias).sum().backward()
    torch.testing.assert_close(hidden.grad, rope)
    torch.testing.assert_close(bias.grad, torch.ones_like(bias))


@pytest.mark.parametrize("result_as_tuple", [True, False])
def test_graph_receives_flat_tensor_inputs(result_as_tuple):
    layer = TransformerLayer.__new__(TransformerLayer)
    nn.Module.__init__(layer)
    layer.config = SimpleNamespace(cuda_graph_impl="local")
    hidden, rope = torch.ones(2), torch.zeros(2)

    def replay(module, args, kwargs):
        assert module is layer and len(args) == 1
        assert args[0] is hidden
        assert kwargs["rotary_pos_cos_sin"] is rope
        assert "aux_inputs" not in kwargs
        return (hidden,) if result_as_tuple else hidden

    layer.cudagraph_manager = replay
    output, aux = layer.forward_interface(hidden, AuxInputs(rotary=RotaryInputs(cos_sin=rope)))
    assert output is hidden and aux.bias is None


@pytest.mark.parametrize("kind", ["none", "single", "local", "global", "both"])
def test_checkpoint_aux_inputs_round_trip(kind):
    local, global_ = torch.randn(2), torch.randn(2)
    rope = {
        "none": None,
        "single": global_,
        "local": (local, None),
        "global": (None, global_),
        "both": (local, global_),
    }[kind]
    inputs = AuxInputs(
        attention_mask=torch.ones(2),
        context=torch.randn(2),
        context_mask=torch.zeros(2),
        rotary=RotaryInputs(pos_emb=rope),
        padding_mask=torch.ones(2),
        input_ids=torch.arange(2),
    )
    metadata, tensors = _pack_checkpoint_inputs(inputs)
    assert metadata.rotary.pos_emb is None
    # Match TransformerBlock's fixed local and global slots even for a single embedding.
    assert len(tensors) == 7
    if kind == "single":
        assert tensors[3] is None and tensors[4] is global_
    assert all(t is None or isinstance(t, torch.Tensor) for t in tensors)
    restored = _unpack_checkpoint_inputs(
        metadata,
        tuple(t.clone() if t is not None else None for t in tensors),
        is_dual_rope=isinstance(rope, tuple),
    )
    for field in ("attention_mask", "context", "context_mask", "padding_mask", "input_ids"):
        assert getattr(metadata, field) is None
        assert getattr(restored, field) is not getattr(inputs, field)
        torch.testing.assert_close(getattr(restored, field), getattr(inputs, field))
    torch.testing.assert_close(restored.rotary.pos_emb, rope)
    assert restored.cp_layout is inputs.cp_layout
    assert restored.recompute is inputs.recompute


def test_checkpoint_rejects_mixed_input_conventions():
    with pytest.raises(TypeError, match="either aux_inputs or flat checkpoint arguments"):
        checkpointed_forward(
            nn.Module(), torch.ones(2), attention_mask=torch.ones(2), aux_inputs=AuxInputs()
        )


@pytest.mark.parametrize("extract", [False, True])
def test_checkpoint_helper_preserves_context_and_gradients(extract):
    class Core(TransformerLayer):
        def __init__(self):
            nn.Module.__init__(self)
            self.config = SimpleNamespace(cuda_graph_impl="none")

        def forward(self, hidden_states, context=None, **kwargs):
            contexts.append(context)
            return hidden_states * 3, context + 1

    block = SimpleNamespace(
        config=SimpleNamespace(
            fp8=False, fp4=False, recompute_method="block", recompute_num_layers=0
        ),
        layers=[Core(), Core()],
        num_layers_per_pipeline_rank=2,
    )
    contexts = []
    hidden = torch.ones(2, requires_grad=True)
    result = checkpointed_forward(
        block,
        hidden,
        attention_mask=None,
        context=torch.zeros(2),
        context_mask=None,
        rotary_pos_emb=None,
        attention_bias=None,
        packed_seq_params=None,
        use_inner_quantization_context=False,
        extract_layer_indices={1} if extract else None,
    )
    if extract:
        result, intermediates = result
        assert intermediates[0] is result
    torch.testing.assert_close(contexts[1], contexts[0] + 1)
    result.sum().backward()
    torch.testing.assert_close(result, hidden * 9)
    torch.testing.assert_close(hidden.grad, torch.full_like(hidden, 9))
