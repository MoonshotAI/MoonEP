"""Runtime rail placement metadata and frame-schedule role constants."""

from dataclasses import dataclass

import torch

# Keep the old REPLICA row empty for consumers of the five-row schedule ABI.
HOME, FOREIGN, REPLICA, LOCAL_FORWARD, OWNER = range(5)


def rail_topology_fields(ranks, width, experts):
    return (('domain_keys', experts * (ranks // width)), ('spans', experts), ('peers', width * (experts // ranks)),
            ('stripes', experts), ('return_offsets', experts + 2))


@dataclass(init=False, repr=False, eq=False)
class RailPlan:
    """Placement in owned/replica slot order, or an explicit dense Torch reference.

    Cross-domain experts always stripe across all rails in each participating domain.
    two_stage[e] is 0 or 1 and only applies to local-only multi-recipient experts:
    1 selects two-stage relay across local recipients, 0 selects direct owner fanout.
    """

    experts_to_copy: torch.Tensor
    two_stage: torch.Tensor
    domain_size: int
    slot_counts: torch.Tensor | None
    allocation: torch.Tensor
    topology: torch.Tensor | None
    topology_rank: int

    def __init__(self, allocation, experts_to_copy, two_stage, domain_size, *, slot_counts=None, topology=None, topology_rank=0):
        self._allocation = allocation
        self.experts_to_copy = experts_to_copy
        self.two_stage = two_stage
        self.domain_size = domain_size
        self.slot_counts = slot_counts
        self.topology, self.topology_rank = topology, topology_rank

    @classmethod
    def device_plan(cls, copies, domain_size, rank=0):
        ranks, slots = copies.shape
        counts = torch.empty((ranks, 2 * slots), dtype=torch.int32, device=copies.device)
        two_stage = torch.empty(ranks * slots, dtype=torch.int32, device=copies.device)
        words = sum(n for _, n in rail_topology_fields(ranks, domain_size, ranks * slots))
        topology = torch.empty(words, dtype=torch.int32, device=copies.device)
        return cls(None, copies, two_stage, domain_size, slot_counts=counts, topology=topology, topology_rank=rank)

    @property
    def allocation(self):
        """Materialize the legacy int64 [R,E] view only on explicit inspection."""
        if self._allocation is not None:
            return self._allocation
        ranks, slots = self.experts_to_copy.shape
        device = self.experts_to_copy.device
        out = torch.zeros((ranks, ranks * slots), dtype=torch.int64, device=device)
        owned = torch.arange(ranks * slots, device=device).view(ranks, slots)
        out.scatter_(1, owned, self.slot_counts[:, :slots].long())
        out.scatter_add_(1, self.experts_to_copy.clamp_min(0).long(), self.slot_counts[:, slots:].long())
        return out

    def clone(self, copies=None):
        if copies is None:
            copies = self.experts_to_copy.clone()
        return type(self)(self._allocation.clone() if self._allocation is not None else None,
                          copies, self.two_stage.clone(), self.domain_size,
                          slot_counts=self.slot_counts.clone() if self.slot_counts is not None else None,
                          topology=self.topology.clone() if self.topology is not None else None,
                          topology_rank=self.topology_rank)

    def cpu(self):
        """Snapshot active slot counts, labels and local two-stage flags for the Torch oracle."""
        if self.experts_to_copy.device.type == 'cpu':
            return self
        return type(self)(self._allocation.cpu() if self._allocation is not None else None,
                          self.experts_to_copy.cpu(), self.two_stage.cpu(), self.domain_size,
                          slot_counts=self.slot_counts.cpu() if self.slot_counts is not None else None)
