# Copyright 2026 Huawei Technologies Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Build the checkpoint's V4-Flash layer prefix and load after EP/FSDP sharding."""

import json
from collections import defaultdict
from pathlib import Path

import torch
from safetensors import safe_open
from torch.distributed.tensor import DTensor
from torch.distributed.tensor._utils import compute_local_shape_and_global_offset
from transformers.models.deepseek_v4.modeling_deepseek_v4 import DeepseekV4RotaryEmbedding

from fsdp_turbo.models.deepseek.deepseek_v4 import (
    build_deepseek_v4_model_args,
    build_deepseek_v4_model_meta,
    prepare_deepseek_v4_model_for_fsdp,
)
from fsdp_turbo.ops import set_ops_backend_config
from load_weights import _GATE_RE, _SHARED_RE, _translate_key

ATTENTION_TYPES = {
    0: "sliding_attention",
    4: "compressed_sparse_attention",
    128: "heavily_compressed_attention",
}


def build_model(model_path, training_config):
    release = json.loads((model_path / "config.json").read_text(encoding="utf-8"))
    layers = training_config.model.num_hidden_layers
    experts = training_config.model.n_routed_experts
    if release["model_type"] != "deepseek_v4" or layers > release["num_hidden_layers"] or (
        experts > release["n_routed_experts"]
    ):
        raise ValueError("Requested model dimensions do not fit the V4-Flash checkpoint")
    ratios = release["compress_ratios"][:layers]
    if len(ratios) != layers:
        raise ValueError("Incomplete checkpoint attention schedule")
    hash_layers = min(layers, release["num_hash_layers"])
    config = build_deepseek_v4_model_args(
        index_topk=release["index_topk"], num_nextn_predict_layers=0,
        use_fused_lightning_indexer=False, indexer_loss_coeff=0.0, ops=training_config.ops,
    )
    config.num_hidden_layers = layers
    config.n_routed_experts = experts
    config.layer_types = [ATTENTION_TYPES[ratio] for ratio in ratios]
    config.mlp_layer_types = ["hash_moe"] * hash_layers + ["moe"] * (layers - hash_layers)
    set_ops_backend_config(training_config.ops)
    model = build_deepseek_v4_model_meta(model_args=config)
    return prepare_deepseek_v4_model_for_fsdp(
        model, device=None, parameter_dtype=torch.bfloat16, move_to_device=False
    ).model


def local_shard(tensor):
    if isinstance(tensor, DTensor):
        _, offsets = compute_local_shape_and_global_offset(tensor.shape, tensor.device_mesh, tensor.placements)
        return tensor.to_local(), offsets
    return tensor, (0,) * tensor.ndim


def copy_slice(file, key, target, offsets, global_shape, crop=False):
    source = file.get_slice(key)
    shape = tuple(source.get_shape())
    if shape != tuple(global_shape) and not (
        crop and len(shape) == len(global_shape) and all(a >= b for a, b in zip(shape, global_shape))
    ):
        raise ValueError(f"{key} has shape {shape}, expected {tuple(global_shape)}")
    slices = tuple(slice(start, start + size) for start, size in zip(offsets, target.shape))
    target.copy_(source[slices] if slices else file.get_tensor(key))


def remap_hash_experts(table, experts):
    """Replace pruned expert IDs while keeping the surviving routes."""
    retained = (table >= 0) & (table < experts)
    remapped = table.masked_fill(~retained, -1)
    offsets = torch.arange(table.shape[1], device=table.device)
    for column in range(table.shape[1]):
        replace = ~retained[:, column]
        preferred = table[replace, column].remainder(experts)
        # Each row has at most top-k - 1 occupied IDs while filling this slot.
        candidates = (preferred[:, None] + offsets).remainder(experts)
        occupied = remapped[replace]
        available = (candidates[:, :, None] != occupied[:, None, :]).all(dim=-1)
        first = available.long().argmax(dim=1, keepdim=True)
        remapped[replace, column] = candidates.gather(1, first).flatten().to(table.dtype)
    return remapped


@torch.no_grad()
def load_sharded_weights(model, weights):
    weight_map = json.loads((weights / "model.safetensors.index.json").read_text(encoding="utf-8"))["weight_map"]
    device = torch.accelerator.current_accelerator()
    # The upstream MoonEP to_empty hook preserves the expert tensors backed by the symmetric heap.
    model.to_empty(device=device)
    state = model.state_dict()
    copies = defaultdict(list)
    loaded = set()
    for key, shard in weight_map.items():
        gate = _GATE_RE.fullmatch(key)
        shared = _SHARED_RE.fullmatch(key)
        if gate:
            layer, name = gate.groups()
            name = "weight" if name == "weight" else "e_score_correction_bias"
            target_name = f"model.layers.{layer}.mlp.gate.{name}"
        elif shared:
            layer, proj = shared.groups()
            name = {"1": "gate_proj", "2": "down_proj", "3": "up_proj"}[proj]
            target_name = f"model.layers.{layer}.mlp.shared_experts.{name}.weight"
        else:
            target_name = _translate_key(key)
            if target_name is not None and target_name not in state:
                # Transformers 5.22 nests the CSA indexer under the compressor.
                target_name = target_name.replace(".self_attn.indexer.", ".self_attn.compressor.indexer.")
        if target_name in state:
            target, offsets = local_shard(state[target_name])
            copies[shard].append((key, target, offsets, state[target_name].shape, bool(gate)))
            loaded.add(target_name)

    # Each rank reads only the released w1/w3/w2 tensors for the experts it owns.
    for layer in range(model.config.num_hidden_layers):
        prefix = f"model.layers.{layer}.mlp.experts."
        gate_up, (start, row, col) = local_shard(state[prefix + "gate_up_proj"])
        down, down_offsets = local_shard(state[prefix + "down_proj"])
        if (row, col) != (0, 0) or down_offsets != (start, 0, 0) or gate_up.shape[0] != down.shape[0]:
            raise RuntimeError("Expected expert weights sharded on the expert axis")
        half = gate_up.shape[1] // 2
        for local_id in range(gate_up.shape[0]):
            base = f"layers.{layer}.ffn.experts.{start + local_id}"
            for proj, target in (
                ("w1", gate_up[local_id, :half]),
                ("w3", gate_up[local_id, half:]),
                ("w2", down[local_id]),
            ):
                key = f"{base}.{proj}.weight"
                copies[weight_map[key]].append((key, target, (0, 0), target.shape, False))
        loaded.update((prefix + "gate_up_proj", prefix + "down_proj"))

    if missing := state.keys() - loaded:
        raise ValueError(f"Checkpoint is missing model tensors: {', '.join(sorted(missing))}")
    for shard, items in copies.items():
        if Path(shard).name != shard or not shard.endswith(".safetensors"):
            raise ValueError(f"Invalid checkpoint shard name: {shard!r}")
        with safe_open(weights / shard, framework="pt", device="cpu") as file:
            for item in items:
                copy_slice(file, *item)

    experts = model.config.n_routed_experts
    for name, buffer in model.named_buffers():
        if name.endswith(".tid2eid"):
            buffer.copy_(remap_hash_experts(buffer.cpu(), experts))
    for module in model.modules():
        if isinstance(module, DeepseekV4RotaryEmbedding):
            # Rotary frequencies are non-persistent and are absent from the checkpoint.
            initialized = DeepseekV4RotaryEmbedding(module.config, device=device)
            for name, buffer in initialized.named_buffers():
                getattr(module, name).copy_(buffer)
