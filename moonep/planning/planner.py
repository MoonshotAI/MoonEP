"""CUDA placement and token-routing planner for unified NVLink and RDMA dispatch."""

import torch

from ..constants import MAX_PLANNING_EXPERTS, MAX_PLANNING_RANKS
from .fused import RdmaPlanningKernel, launch
from .histogram import RdmaHistogram


def _prepare_topk(topk):
    if topk.is_contiguous():
        return topk.view(-1), ()
    return topk, tuple(zip(topk.shape, topk.stride()))


def supported(ranks, experts, width, capacity):
    return (
        0 < ranks <= MAX_PLANNING_RANKS
        and 0 < experts <= MAX_PLANNING_EXPERTS
        and experts % ranks == 0
        and 1 <= width <= ranks
        and ranks % width == 0
        and 0 < capacity <= (2**31 - 1) // ranks
    )


class RdmaPlanner:
    """Reusable device workspace for fused RDMA histogram exchange, placement, and routing."""

    def __init__(self, transport, experts, capacity, *, routing, num_sms=None, histogram_buffer=None, comm_arg=None):
        ranks = transport.world_size
        domain_size = transport.lsa_size
        if not supported(ranks, experts, domain_size, capacity):
            raise ValueError("unsupported CUDA placement shape or int32 capacity")
        if not routing:
            raise ValueError("routing geometry is required for RdmaPlanner")
        device = torch.device("cuda", transport.device)
        self.capacity = capacity
        self.num_sms = num_sms
        self.device = device
        shape = RdmaPlanningKernel(
            ranks, domain_size, experts, capacity, transport.lsa_multimem_enabled,
            routing=routing, num_sms=num_sms, device_index=transport.device,
        )
        self.ctas = shape.ctas
        self.workspace = torch.empty(shape.words, dtype=torch.int32, device=device)
        self.route_workspace = torch.empty(shape.tokens.words, dtype=torch.int32, device=device)
        self.barrier = torch.zeros(4, dtype=torch.int32, device=device)
        self.global_counts = torch.empty(experts, dtype=torch.int32, device=device)
        self.default_quotas = torch.full((ranks,), capacity, dtype=torch.int32, device=device)
        self.histogram = RdmaHistogram(transport, experts, buffer=histogram_buffer, comm_arg=comm_arg)

    @classmethod
    def _for_transport(cls, transport, experts, capacity, *, routing, num_sms=None, histogram_buffer=None, comm_arg=None):
        """Collectively prepare an online solver using the owning Buffer's topology."""
        return cls(transport, experts, capacity, routing=routing, num_sms=num_sms,
                   histogram_buffer=histogram_buffer, comm_arg=comm_arg)

    def close(self, *, transport_drained: bool = False):
        """Retire the histogram. Set transport_drained only after the collective drain."""
        if self.histogram is not None:
            self.histogram.close(transport_drained=transport_drained)
            self.histogram = None

    def check_token_quotas(self, quotas):
        if not isinstance(quotas, torch.Tensor):
            raise TypeError("dispatch token_quotas must be a torch.Tensor")
        if (quotas.device != self.device or quotas.dtype != torch.int32
                or quotas.shape != self.default_quotas.shape or not quotas.is_contiguous()):
            raise ValueError("token_quotas must be a contiguous [R] int32 tensor on the Buffer device")

    def route(self, ctx, topk, counts, cu_seqlens, plan, *, token_quotas=None):
        if (topk.device != self.device or topk.dtype != torch.int32 or topk.numel() != ctx['N']
                or counts.device != self.device or counts.dtype != torch.int32
                or counts.shape != (ctx.get('num_experts', ctx['E']),) or not counts.is_contiguous()):
            raise ValueError('expected int32 top-k routes and a contiguous [E] histogram on the Buffer device')
        topk, layout = _prepare_topk(topk)
        routing = (ctx['N'], ctx['K'], ctx['NvS'], ctx['token_padding'], layout)
        tensors = (topk, plan.dst.flatten(), self.route_workspace,
                   cu_seqlens, plan.zero_fill_ranges, ctx['meta_buf'].narrow(0, ctx['LINKS_OFF'], ctx['NvS']),
                   plan.dup_counts)
        quotas = ctx.get('rank_token_quotas') if token_quotas is None else token_quotas
        if quotas is not None:
            self.check_token_quotas(quotas)
        return launch(self, counts, self.histogram, output=plan.rail, routing=routing, route_tensors=tensors,
                      quotas=quotas, num_valid_tokens=plan.num_valid_tokens)
