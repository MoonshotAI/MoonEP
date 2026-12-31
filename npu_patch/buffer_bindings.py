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

"""Storage parameters for the native Buffer API, without a scheduling protocol.

Allocate/register symmetric sources before SHMEM init; prepare these bindings
after init and before hot work. The caller still owns final-use/reuse ordering.
Callers must select storage compatible with the Buffer's layout and device.
"""

from dataclasses import dataclass

import torch

from .buffer_c import sym_tensor
from .shmem_runtime import ShmemRuntime


def tensor_signature(tensor):
    """Metadata only: detect rebinding without reading device data/versions."""
    storage = tensor.untyped_storage()
    return (tensor.data_ptr(), tuple(tensor.shape), tuple(tensor.stride()),
            tensor.storage_offset(), tensor.dtype, tensor.device,
            storage._cdata, storage.nbytes())


def symmetric_source(source):
    if not ShmemRuntime.is_initialized():
        raise RuntimeError("initialize buffer-backed SHMEM before preparing bindings")
    if getattr(ShmemRuntime, '_poisoned', False):
        raise RuntimeError("binding preparation requires healthy SHMEM")
    if getattr(source, '_vmm_allocation', None) is None:
        raise ValueError("expected a registered VMM source tensor")
    return sym_tensor(source)


def overlaps(left, right):
    if left.device != right.device:
        return False
    a, b = left.data_ptr(), right.data_ptr()
    return (a < b + right.numel() * right.element_size() and
            b < a + left.numel() * left.element_size())


@dataclass(frozen=True, eq=False, repr=False)
class CommBuffers:
    """Prepared hidden/route views. Obtain with Buffer.prepare_comm_buffers.

    No allocation, lease, generation or completion state is owned by this value.
    Backing references keep the original source metadata/physical owners alive;
    callers must keep the tensors' storage and layout fixed while bound.
    """

    hidden: torch.Tensor
    route: torch.Tensor
    sources: tuple


@dataclass(frozen=True, eq=False, repr=False)
class ExpertPointerBinding:
    """Prepared expert addresses and one symmetric communication buffer.

    Weight prefetch reads expert_tensors; gradient reduction writes them.
    The caller keeps addresses fixed and orders final consumers before reuse.
    """

    expert_tensors: tuple
    expert_views: tuple
    comm_buffer: torch.Tensor
    comm_buffer_source: torch.Tensor
    expert_ptrs: torch.Tensor
    tensor_signatures: tuple

    def validate_expert_tensors(self, expert_tensors):
        """Reject replaced expert tensors or changed storage/layout."""
        validate_unchanged(tuple(expert_tensors), self.tensor_signatures)


@dataclass(frozen=True, eq=False, repr=False)
class WeightPrefetchBinding:
    """Reusable slot view and device pointer table for one Buffer's prefetches.

    Obtain with Buffer.prepare_weight_prefetch_binding. Keep the registered
    slot layout and backing fixed. Each submission supplies its own weights.
    """

    comm_buffer: torch.Tensor
    comm_buffer_source: torch.Tensor
    expert_ptrs: torch.Tensor
    local_shape: tuple[int, int, int]
    expert_bytes: int
    slot_ranges: tuple[tuple[int, int], ...]
    _comm_stream: torch.Stream


@dataclass(frozen=True, eq=False, repr=False)
class GradReduceBinding:
    """Reusable FP32 slot view and device table for gradient destinations.

    Obtain with Buffer.prepare_grad_reduce_binding. The slot backing stays
    fixed; each submission supplies the current accumulation targets.
    """

    comm_buffer: torch.Tensor
    comm_buffer_source: torch.Tensor
    expert_ptrs: torch.Tensor
    _comm_stream: torch.Stream


def validate_unchanged(refs, signatures):
    if tuple(tensor_signature(ref) for ref in refs) != signatures:
        raise ValueError("prepared storage was rebound or its layout changed")


def comm_context(ctx, buffers):
    """Select the symmetric data banks for one call, sharing control and workspace.

    Each EP rank must select the corresponding banks for the collective.
    The caller orders submissions that share the workspace.
    """
    if not ShmemRuntime.is_initialized() or getattr(ShmemRuntime, '_poisoned', False):
        raise RuntimeError('explicit communication storage requires initialized healthy SHMEM')
    if not isinstance(buffers, CommBuffers):
        raise TypeError("buffers must be CommBuffers")
    local = dict(ctx)
    local['_comm_owner_ctx'] = ctx
    local['hidden_buf'] = local['hidden_buf_local'] = buffers.hidden
    local['weights_buf'] = local['weights_buf_local'] = buffers.route
    return local
