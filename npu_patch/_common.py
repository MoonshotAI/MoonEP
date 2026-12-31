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

"""
Ascend port shared helpers for ``npu_patch``.

Replaces the VMM/multicast alignment and IPC-fd machinery of ``moonep/buffer.py``
with shmem (cann-shmem) symmetric-memory primitives. Everything here is
host-side; device-side symmetric addressing lives in the migrated kernels
(``aclshmem_ptr`` at the kernel seam).

Import notes (verified against the vendored shmem source):
  - ``shmem.core`` re-exports only ``init_final``/``rma``/``memory`` names, so
    ``Buffer`` is NOT ``core.Buffer`` — import it from ``shmem.core.utils``.
  - ``my_pe``/``n_pes``/``SignalOp``/``ComparisonType``/``init_status`` live in
    ``shmem.core.direct`` (not re-exported at ``core`` level).
  - ``construct_tensor_from_ptr`` is NOT in ``shmem.__all__`` (and the module's
    ``__getattr__`` only loads natives for names in ``__all__``), so it is not
    a reliable ``shmem.construct_tensor_from_ptr`` accessor. Use the public
    ``shmem.aclshmem_create_tensor`` instead and recover the ``Buffer`` handle
    from the returned tensor's ``data_ptr()``.
"""

from __future__ import annotations

import os

import torch

from .planning import RANKS_PER_SERVER

from ._C import (
    acl_shmem_putmem,
    acl_shmem_getmem,
    acl_shmem_barrier_all,
    acl_shmem_barrier_all_on_stream,
)


ACLSHMEM_DATA_OP_MTE = 0x01
ACLSHMEM_DATA_OP_UDMA = 0x08


class SymBuffer:
    """Symmetric memory handle (addr + length), replacing
    shmem.core.utils.Buffer."""

    __slots__ = ("addr", "length")

    def __init__(self, addr: int, length: int):
        self.addr = int(addr)
        self.length = int(length)


# --- Original implementation (plan A: shmem Python package) ---
# import shmem.core as core
# from shmem.core.utils import Buffer as SymBuffer

# shmem symmetric-heap page size (DEVICE_LARGE_PAGE_SIZE). Only the per-PE heap
# ``mem_size`` passed to ``core.init`` must be a multiple of this (see
# Troubleshooting_FAQs: non-2MiB-aligned mem_size fails). Individual allocations
# (``aclshmem_create_tensor`` / ``core.buffer``) need NO 2 MiB padding: the
# symmetric allocator aligns each allocation internally, so chunk sizes are used
# exactly as requested on Ascend.
SHMEM_LARGE_PAGE = 2 * 1024 * 1024

_ELEM_SIZE = {
    torch.float32: 4,
    torch.bfloat16: 2,
    torch.int32: 4,
    torch.uint8: 1,
}


# ================================================================
# Symmetric-heap sizing.
#
# The per-PE ``mem_size`` passed to ``core.init`` must cover every symmetric
# allocation made in the process. Symmetric memory is collective: every rank
# reserves the same footprint on its own heap, so the required size depends only
# on the model config — seqlen (S), topk count (K), expert count (E), the hidden
# sizes (H, H') and the number of EP ranks (R). All sizes below are per rank.
# ================================================================

# Barrier signal words per rank (dedicated symmetric ``barrier_buf`` chunk).
BARRIER_SLOTS = 3
# Default per-op symmetric workspace for the RMA-capable ops (dispatch/combine).
OP_WS_BYTES_DEFAULT = 16 * 1024 * 1024


def planning_symmetric_workspace_nbytes(
    E: int, NvS: int, R: int, *, server_dedup: bool = False,
    ranks_per_server: int = RANKS_PER_SERVER,
) -> int:
    """Bytes of Planning's per-rank symmetric communication workspace.

    The regions hold local TPE, source-side duplicate payload metadata and the
    compact duplicate results exchanged between ranks. All offsets are aligned
    to 32 bytes, matching the host launcher and device kernel layout.
    """
    align_elems = 8

    def align_up(value: int) -> int:
        return ((value + align_elems - 1) // align_elems) * align_elems

    dup_rank_counts_off = align_up(E)
    # Count and prefix exchanges each reserve one 32-byte slot per peer.
    # Payload completion reserves one flag per source rank.
    dup_payload_done_off = dup_rank_counts_off + 2 * R * align_elems
    dup_groups_off = dup_payload_done_off + align_up(R)
    dup_loffs_off = dup_groups_off + align_up(NvS * 3)
    if server_dedup and ranks_per_server not in (8, 16):
        raise ValueError('supported server domains are 8 (A5) and 16 (A3 MTE server dedup)')
    dup_capacity = ranks_per_server * NvS if server_dedup else NvS
    required_ints = dup_loffs_off + align_up(dup_capacity)
    assert required_ints <= 2**31 - 1, "planning symmetric workspace exceeds int32 device offsets"
    return required_ints * 4


# Weight aggregation gives each source an exclusive inbox and each worker AIV an exclusive local staging.
WEIGHT_AGG_REGION_BYTES = 256 * 1024
WEIGHT_AGG_STAGING_AIVS = 16
WEIGHT_AGG_STAGING_BYTES = 256 * 1024
WEIGHT_AGG_DEBUG_BYTES = 1024


def weight_agg_capacity_entries() -> int:
    # Keep in sync with the kernel region header, segment header, and per-record byte size.
    return (WEIGHT_AGG_REGION_BYTES - 64) // 8


def validate_server_dispatch_ranks(R: int) -> None:
    # Keep the Python entry points consistent with the native/kernel launch check.
    # This is dispatch-specific; planning and combine have separate limits.
    if R != RANKS_PER_SERVER and not (16 <= R <= 512 and R % 16 == 0):
        raise ValueError(
            f"server dedup dispatch requires R=8 or a multiple of 16 up to 512; got R={R}")


def dispatch_sync_buffer_nbytes(R: int, *, server_dedup: bool = False) -> int:
    # Region order matches the address computation in the Dispatch UDMA kernel.
    token_control = R * 16 * 6 * 512
    if not server_dedup:
        return token_control
    return (token_control + 16 * 4 * 512 + R * WEIGHT_AGG_REGION_BYTES
            + WEIGHT_AGG_STAGING_AIVS * WEIGHT_AGG_STAGING_BYTES + WEIGHT_AGG_DEBUG_BYTES)


def compute_shmem_mem_size(
    S: int,
    H: int,
    K: int,
    E: int,
    H_prime: int,
    num_ep_ranks: int,
    *,
    op_ws_bytes: int = OP_WS_BYTES_DEFAULT,
    num_reduce_buffers: int = 3,
    num_prefetch_slots: int = 3,
    owner_weight_bytes: int = 0,
) -> int:
    """Per-PE symmetric heap bytes required to run MoonEP with the given config.

    Sums every symmetric allocation the Buffer and the framework make, then
    rounds up to the 2 MiB large page (``core.init`` requires ``mem_size`` to be
    2 MiB-aligned). With ``B = E // num_ep_ranks`` (this rank's expert share)
    and ``NvS = S * K``, the itemized calculation is:

      Buffer symmetric chunks (per rank):
        hidden_buf  [NvS, H]           bf16 : NvS * H * 2
        weights_buf [NvS]              int32: NvS * 4
        barrier_buf [BARRIER_SLOTS]    int32: BARRIER_SLOTS * 4
        dispatch_sync_buffer                 : Rank Token completion + credit slots
      RMA op workspaces:
        Planning exact communication workspace
        dispatch + combine: 2 * op_ws_bytes
      Grad-reduce buffers [B, H, H']   fp32 : num_reduce_buffers * B * H * H' * 4
      Prefetch weight slots [B, H, H'] bf16 : num_prefetch_slots * B * H * H' * 2
      owner_weight_bytes: caller-supplied extra (e.g. single-owner weight tensors
        the framework allocates outside the Buffer).

    The result is a lower bound for the default counts; a framework that
    allocates more or fewer extra symmetric tensors passes the matching
    parameters. Equal on every rank (B/R are global). Note: on the
    buffer-backed path the heap size is determined by the VMM descriptors
    registered with init_with_buffer; this function is a budgeting estimate
    only (legacy ``ShmemRuntime.init(mem_size=...)`` was removed).
    """
    R = num_ep_ranks
    assert E % R == 0, f"E ({E}) must be divisible by R ({R})"
    B = E // R
    NvS = S * K

    buffer_chunks = (
        NvS * H * 2                # hidden_buf (bf16)
        + NvS * 4                  # weights_buf (int32)
        + BARRIER_SLOTS * 4        # barrier_buf (int32)
        + dispatch_sync_buffer_nbytes(R)
    )
    op_workspaces = planning_symmetric_workspace_nbytes(E, NvS, R) + 2 * op_ws_bytes
    grad_reduce = num_reduce_buffers * B * H * H_prime * _ELEM_SIZE[torch.float32]
    prefetch = num_prefetch_slots * B * H * H_prime * _ELEM_SIZE[torch.bfloat16]

    total = (
        buffer_chunks + op_workspaces + grad_reduce + prefetch
        + int(owner_weight_bytes)
    )
    # mem_size must be 2 MiB-aligned (only the heap itself needs this on Ascend).
    return ((total + SHMEM_LARGE_PAGE - 1) // SHMEM_LARGE_PAGE) * SHMEM_LARGE_PAGE


def sym_view(buf: SymBuffer, byte_off: int, nbytes: int) -> SymBuffer:
    """Return a sub-range of a local symmetric allocation as an shmem Buffer.

    The address is the *local symmetric* address; ``put``/``get`` translate it
    to the target PE internally (pass ``pe``). Byte offsets follow the ``ctx``
    meta-layout constants, so the CUDA meta layout carries over unchanged.
    """
    return SymBuffer(buf.addr + byte_off, nbytes)


def tensor_buffer(t: torch.Tensor) -> SymBuffer:
    """Transient shmem Buffer view over a tensor.

    For a tensor allocated from the shmem heap (``create_sym_dist_tensor`` /
    ``aclshmem_create_tensor``), ``t.data_ptr()`` is the local symmetric base;
    this wraps it in the ``Buffer`` handle the shmem Python API expects for
    put/get/signal and for ``core.free``. The handle is transient — the tensor
    remains the single owner of the address.
    """
    return SymBuffer(t.data_ptr(), t.numel() * t.element_size())


def sym_put(local_chunk: torch.Tensor, byte_off: int, src: SymBuffer, pe: int, stream: int) -> None:
    """Copy local ``src`` to ``pe``'s symmetric region at ``byte_off`` of ``local_chunk``.

    Plan B: C-interface on_stream non-blocking RMA (aligned with core.put
    semantics; no quiet internally); the stream argument is kept and
    synchronization is the caller's responsibility via
    barrier/synchronize.
    """
    acl_shmem_putmem(local_chunk.data_ptr() + byte_off, src.addr, src.length,
                     pe, stream)
    # --- Original implementation (plan A: core.put) ---
    # core.put(sym_view(tensor_buffer(local_chunk), byte_off, src.length), src, pe, stream)


def sym_get(local_chunk: torch.Tensor, byte_off: int, dst: SymBuffer, pe: int, stream: int) -> None:
    """Copy ``pe``'s symmetric region at ``byte_off`` of ``local_chunk`` into local ``dst``.

    Plan B: C-interface on_stream non-blocking RMA (aligned with core.get
    semantics; no quiet internally); the stream argument is kept and
    synchronization is the caller's responsibility via
    barrier/synchronize.
    """
    acl_shmem_getmem(dst.addr, local_chunk.data_ptr() + byte_off, dst.length,
                     pe, stream)
    # --- Original implementation (plan A: core.get) ---
    # core.get(dst, sym_view(tensor_buffer(local_chunk), byte_off, dst.length), pe, stream)


def sym_get_into(
    local_chunk: torch.Tensor, byte_off: int, dst_tensor: torch.Tensor, pe: int, stream: int
) -> None:
    """Materialize a remote rank's symmetric region into a local NPU tensor.

    This is the Ascend replacement for CUDA's VMM "single-owner tensor visible
    everywhere": a remote rank's chunk (or chunk slice) is fetched into a local
    tensor via host RMA. Plan B: C-interface on_stream non-blocking
    implementation; the stream argument is kept and synchronization is the
    caller's responsibility.
    """
    nbytes = dst_tensor.numel() * dst_tensor.element_size()
    acl_shmem_getmem(dst_tensor.data_ptr(), local_chunk.data_ptr() + byte_off,
                     nbytes, pe, stream)
    # --- Original implementation (plan A: core.get) ---
    # core.get(
    #     tensor_buffer(dst_tensor),
    #     sym_view(tensor_buffer(local_chunk), byte_off, dst_tensor.numel() * dst_tensor.element_size()),
    #     pe, stream,
    # )


def sym_put_from(
    local_chunk: torch.Tensor, byte_off: int, src_tensor: torch.Tensor, pe: int, stream: int
) -> None:
    """Push a local NPU tensor into a remote rank's symmetric region.

    Plan B: C-interface on_stream non-blocking implementation; the stream
    argument is kept and synchronization is the caller's responsibility.
    """
    nbytes = src_tensor.numel() * src_tensor.element_size()
    acl_shmem_putmem(local_chunk.data_ptr() + byte_off, src_tensor.data_ptr(),
                     nbytes, pe, stream)
    # --- Original implementation (plan A: core.put) ---
    # core.put(
    #     sym_view(tensor_buffer(local_chunk), byte_off, src_tensor.numel() * src_tensor.element_size()),
    #     tensor_buffer(src_tensor),
    #     pe,
    #     stream,
    # )


def record_streams(tensors, stream: torch.Stream) -> None:
    """Record ``stream`` against tensors so torch does not free them early."""
    for t in tensors:
        if t is not None:
            t.record_stream(stream)


def _async_barrier_enabled() -> bool:
    """Whether the async (on-stream) cross-rank barrier primitive is used.

    Defaults to on. Set ``ASCEND_MOONEP_ASYNC_BARRIER=0`` to fall back to the
    historical host-blocking ``acl_shmem_barrier_all()`` (correct but not
    async) if the on-stream primitive misbehaves on a given CANN/shmem build.
    """
    raw = os.environ.get("ASCEND_MOONEP_ASYNC_BARRIER")
    if raw is not None:
        return raw.strip().lower() in ("1", "true", "yes", "on")
    return True


def cross_rank_barrier(ctx: dict, stream: int) -> None:
    """Host-side cross-rank barrier (inter_rank_sync for dispatch/combine).

    Async version (default): non-blocking -- enqueues the cross-rank full
    barrier onto ``stream`` via ``acl_shmem_barrier_all_on_stream`` (works
    with both buffer-backed bootstraps, UID and ip_port/DEFAULT). The
    device/stream aligns all ranks and drains the cross-rank RMA pending on
    that stream before releasing, during async execution. The host does not
    block; combined with the api async path launching kernels on a dedicated
    comm_stream this yields true async.

    Each call advances the process-wide ``_barrier_round`` so back-to-back
    async ops drive distinct barrier generations (a slow rank's unfinished
    round cannot be wrongly consumed by a fast rank entering the next round;
    this avoids deadlocking on the shared sync_counter).

    ``stream`` is the caller's current/comm stream ``npu_stream`` handle,
    forwarded verbatim to the on-stream primitive.
    ``ASCEND_MOONEP_ASYNC_BARRIER=0`` falls back to the historical
    host-blocking ``acl_shmem_barrier_all()`` (correct but not async; the
    fallback when the on-stream primitive is unavailable).
    """
    ctx['_barrier_round'] = int(ctx.get('_barrier_round', 0)) + 1
    if _async_barrier_enabled():
        acl_shmem_barrier_all_on_stream(stream)
    else:
        # Fallback: historical host-blocking global barrier + drains pending RMA.
        acl_shmem_barrier_all()
