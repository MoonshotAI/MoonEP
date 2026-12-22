"""Registered mailboxes for the distributed routing count exchange."""

import ctypes

import nccl.core as nccl
import torch

from ..transport import WindowTensor, _allocated_gin_contexts, _usable_gin_contexts
from .exchange import ExchangeLayout


class RdmaHistogram:
    """Private GIN completion signals and double-buffered routing count mailboxes.

    Construct and close collectively on the owning Buffer's comm transport. Use one
    ordered stream for successive invocations. A peer cannot send epoch k+2
    until it has observed our epoch k+1 signal, issued after our epoch k reads.
    The routing mailbox puts the raw source row and its domain total on the same
    rail. The solver can start once all domain totals arrive. A separate LSA
    rendezvous publishes each same-rail sum for the token CTAs' source prefix.
    The next epoch's LSA handshake protects reuse of the local banks.
    Each rail warp owns one allocated GIN context and flushes it before kernel exit.
    """

    def __init__(self, transport, experts, *, buffer: WindowTensor | None = None, comm_arg=None):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("prepare the histogram before CUDA Graph capture")
        self.transport = transport
        self.host_comm = transport.comm
        self.domain_size = transport.lsa_size
        self.device = transport.device
        self.nranks = transport.world_size
        self.experts = experts
        if experts < 1 or experts % self.nranks:
            raise ValueError("histogram requires a positive expert count divisible by the number of ranks")
        self.multicast = transport.lsa_multimem_enabled
        domains = self.nranks // self.domain_size
        layout = ExchangeLayout(self.nranks, self.domain_size, experts)
        self.epoch = torch.zeros(1, dtype=torch.int64, device=self.device)
        self.resource = None
        if buffer is None:
            self.buffer = transport.allocate((layout.words,), torch.int32)
            self._owns_buffer = True
        else:
            if not isinstance(buffer, WindowTensor) or buffer.window._owner is not transport or not buffer.window.is_valid:
                raise ValueError("histogram buffer must be a live window binding on this transport")
            if buffer.tensor.dtype != torch.int32 or buffer.tensor.numel() != layout.words or buffer.offset % 16:
                raise ValueError("histogram buffer must be a 16-byte aligned int32 view of the exchange layout")
            self.buffer = buffer
            self._owns_buffer = False
        try:
            if domains == 1:
                self.gin_teams = 0
                self.comm_arg = comm_arg if comm_arg is not None else transport.comm_arg
            else:
                req = nccl.NCCLDevCommRequirements(lsa_multimem=self.multicast, lsa_barrier_count=1)
                req.gin_connection_type = nccl.NcclGinConnectionType.RAIL
                # Keep at least one warp free in CTA 0 so placement overlaps flush.
                req.gin_context_count = min(7, domains - 1)
                req.gin_signal_count = domains
                req.gin_strong_signals_required = False
                self.resource = self.host_comm.create_dev_comm(requirements=req)
                self.gin_teams = _usable_gin_contexts(req.gin_context_count, _allocated_gin_contexts(self.resource))
                if not self.gin_teams:
                    raise RuntimeError("NCCL allocated no GIN contexts for the distributed histogram")
                self.comm_arg = ctypes.c_void_p(self.resource.ptr)
        except BaseException:
            if self.resource is not None:
                self.resource.close()
            if self._owns_buffer:
                self.transport.unregister([self.buffer.window])
            raise

    def close(self, *, transport_drained: bool = False):
        if self.comm_arg is not None:
            if self._owns_buffer:
                self.transport.unregister([self.buffer.window])
            elif not transport_drained:
                # Kernels can still update epoch when both NCCL resources are borrowed.
                self.transport.synchronize()
            if self.resource is not None:
                self.resource.close()
                self.resource = None
            self.comm_arg = None
