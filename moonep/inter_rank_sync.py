"""
MoonEP inter-rank sync - unified CuTe DSL NVLink/RDMA cross-rank barrier kernel.

Used to align EP ranks before launching planning or staging work so timings
are less affected by upstream stream skew.
- Single NVLink domain (D == 1): one NVLS/LSA rendezvous.
- Multi-domain RDMA (D > 1): LSA -> leaders' GIN rail -> LSA rendezvous.
"""

import functools

import torch
import cuda.bindings.driver as cuda

import cutlass
import cutlass.cute as cute
from cutlass import Int32
import nccl.core.device.cute as nccl_cute

from ._common import griddepcontrol_launch_dependents, griddepcontrol_wait
from ._launch import compile_kernel, fake_tensor, is_pdl_supported
from .nccl_ffi import as_comm, fake_comm


@cute.jit
def leader_sync(comm, coop, is_leader: cutlass.Constexpr,
                network: cutlass.Constexpr, multimem: cutlass.Constexpr,
                slot: cutlass.Constexpr):
    # Main LSA slots 0/1 remain reserved for workload protocols.
    # Slot 3 is the presync on both LSA and the physical leaders' rail.
    local = nccl_cute.lsa_default(coop, comm, index=2 + slot,
                                  multimem=multimem, mm_handle=comm.lsa_multimem)
    local.sync(coop, nccl_cute.MemoryOrder.ACQ_REL)
    if cutlass.const_expr(network):
        if cutlass.const_expr(is_leader):
            gin = comm.gin(nccl_cute.GinBackendMask.ALL, 0)
            remote = nccl_cute.rail_gin(coop, gin, comm, index=2 + slot)
            remote.sync(coop, nccl_cute.MemoryOrder.ACQ_REL, nccl_cute.GinFenceLevel.NONE)
            # Receiving peers' readiness does not complete our own queued signals.
            # Retire the outgoing rail signals before releasing the LSA team.
            gin.flush(coop, nccl_cute.MemoryOrder.ACQUIRE)
            remote.destroy()
        local.sync(coop, nccl_cute.MemoryOrder.ACQ_REL)
    local.destroy()


class InterRankSyncKernel:
    """Single-warp inter-rank barrier over LSA (and leaders' rail when D > 1)."""

    def __init__(self, is_leader: bool, network: bool, multimem: bool, *, use_pdl: bool = False):
        self.is_leader = is_leader
        self.network = network
        self.multimem = multimem
        self.use_pdl = use_pdl

    @cute.jit
    def __call__(self, comm, device_bar: cute.Tensor, stream: cuda.CUstream):
        # The barrier tensor selects the device and its current stream for this handle-only kernel.
        self.kernel(as_comm(comm)).launch(
            grid=(1, 1, 1), block=(32, 1, 1), stream=stream, use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(self, comm):
        if cutlass.const_expr(self.use_pdl):
            griddepcontrol_wait()
        leader_sync(
            comm,
            nccl_cute.warp(),
            cutlass.const_expr(self.is_leader),
            cutlass.const_expr(self.network),
            cutlass.const_expr(self.multimem),
            1,
        )
        # Trigger dependents only after the cross-rank rendezvous completes so
        # a downstream grid cannot claim SMs while peers are still syncing.
        if cutlass.const_expr(self.use_pdl):
            griddepcontrol_launch_dependents()


@functools.lru_cache(maxsize=None)
def _get_compiled(is_leader: bool, network: bool, multimem: bool, device_index: int):
    kernel = InterRankSyncKernel(
        is_leader=is_leader,
        network=network,
        multimem=multimem,
        use_pdl=is_pdl_supported(device_index),
    )
    return compile_kernel(kernel, fake_comm(), fake_tensor(Int32, (1,)))


def launch_inter_rank_sync(ctx: dict) -> None:
    """Launch a rank rendezvous on the current stream, for NVLink or RDMA.

    Calls on one Buffer must be stream-ordered on every rank.
    This is readiness synchronization, not a replacement for payload drains.
    """
    transport = ctx.get('transport') or ctx.get('rdma')
    assert transport is not None, "launch_inter_rank_sync requires a live transport"
    transport._check_live()
    device = torch.cuda.current_device()
    if device != transport.device:
        raise ValueError('Inter-rank sync must run on the Buffer device')
    compiled = _get_compiled(transport.rail == 0, transport.enabled,
                             transport.lsa_multimem_enabled, device)
    compiled(ctx['comm_arg'], ctx['grid_sync_bar'])
