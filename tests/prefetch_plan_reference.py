"""Handcrafted plans for testing direct copies, fanout and relay completion."""


def terminal_plan(domain, *, mixed=False, chain=False):
    """Cover direct copies, owner fanout and forwarding shards."""
    import torch
    from moonep.planning import RailPlan
    from tests.rdma_planning_reference import validate_allocation
    ranks, epn = 4, 4
    allocation = torch.zeros((ranks, ranks * epn), dtype=torch.int64)
    for expert in range(ranks * epn):
        allocation[expert // epn, expert] = 1
    two_stage = torch.zeros((ranks * epn,), dtype=torch.int32)

    def copy(expert, targets, stage=0):
        allocation[targets, expert] = 1
        two_stage[expert] = stage

    copy(0, [1])                         # terminal remote relay
    copy(8, [3])
    if mixed or chain:
        copy(4, [0])                     # local single-recipient direct copy
    if mixed:
        copy(1, [1])
        copy(2, [1])
        copy(3, [1, 2], 1 if domain == 4 else 0)  # two-stage local relay when domain=4, cross-domain when domain=2
        copy(5, [0])
        copy(12, [2])
        if domain == 4:
            copy(6, [0, 3], 0)           # direct owner fanout for multi-recipient local expert
    copies = validate_allocation(allocation.sum(0), allocation, domain, 8)
    return RailPlan(allocation, copies, two_stage, domain)
