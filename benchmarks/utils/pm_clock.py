"""Cross-rank clock calibration for raw GPU PM and Activity timestamps."""

from uuid import uuid4


def capture_id(group):
    """Tag one collective replay, including captures that reuse an output directory."""
    import torch.distributed as dist

    token = [uuid4().hex if dist.get_rank(group) == 0 else None]
    src = 0 if group is None else dist.get_global_rank(group, 0)
    dist.broadcast_object_list(token, src=src, group=group)
    return token[0]


def enqueue_clock_barriers(sync):
    """Enqueue two full-group barrier kernels on the capture stream.

    The first barrier absorbs arrival skew; the second gives a tighter clock
    bound. Trailing barriers are captured in a separate graph and replayed only
    after all ranks finish the workload so fast ranks do not inject barrier
    traffic into a slow rank's tail.
    """
    if sync is not None:
        sync()
        sync()


def split_clock_barriers(activities, token):
    """Remove the two leading and two trailing calibration barrier kernels."""
    graph = sorted((r for r in activities if r['graph']), key=lambda r: r['start'])
    if len(graph) <= 4:
        raise ValueError('Expected a workload graph followed by a post-workload clock calibration graph')
    before, workload, after = graph[:2], graph[2:-2], graph[-2:]
    work_graphs = {r['graph'] for r in before + workload}
    post_graphs = {r['graph'] for r in after}
    if len(work_graphs) != 1 or len(post_graphs) != 1 or not work_graphs.isdisjoint(post_graphs):
        raise ValueError('Expected one workload graph followed by a separate post-workload clock calibration graph')
    markers = before + after
    marker_nodes = {(r['graph'], r['graph_node']) for r in markers}
    workload_nodes = {(r['graph'], r['graph_node']) for r in workload}
    if (any(r['kind'] != 0 for r in markers)
            or len({(r['device'], r['name'], r['context']) for r in markers}) != 1
            or len(marker_nodes) != 4
            or not marker_nodes.isdisjoint(workload_nodes)):
        raise ValueError('Clock calibration requires matching barrier kernels in four distinct graph nodes')
    return workload, dict(
        capture_id=token,
        before=[[r['start'], r['end']] for r in before],
        after=[[r['start'], r['end']] for r in after],
    )


def clock_offset_bounds(root, local, window, rank):
    """Bound rank0_GPU_ns - local_GPU_ns over this short replay.

    A collective barrier cannot return on any rank before every rank enters.
    Its root and local Activity intervals therefore overlap on a common clock.
    Intersect the constraints for all four barriers, assuming a constant offset.
    """
    if not root.get('capture_id') or local.get('capture_id') != root['capture_id']:
        raise ValueError(f'Rank {rank}: clock calibration belongs to a different capture')
    bounds = []
    for side in ('before', 'after'):
        if len(root.get(side, [])) != 2 or len(local.get(side, [])) != 2:
            raise ValueError(f'Rank {rank}: missing {side} clock calibration barriers')
        for ref, observed in zip(root[side], local[side]):
            if (len(observed) != 2 or not all(type(t) is int for t in observed)
                    or not 0 < observed[0] < observed[1]):
                raise ValueError(f'Rank {rank}: invalid {side} clock calibration timestamps')
            bounds.append((ref[0] - observed[1], ref[1] - observed[0]))
    sequence = [*local['before'], [window['start'], window['end']], *local['after']]
    # Same-stream graph nodes are ordered. Raw CUPTI end/start timestamps of
    # adjacent nodes can overlap slightly even on that stream.
    if any(a[0] >= b[0] or a[1] >= b[1] for a, b in zip(sequence, sequence[1:])):
        raise ValueError(f'Rank {rank}: clock calibration does not bracket the workload')
    low = max(pair[0] for pair in bounds)
    high = min(pair[1] for pair in bounds)
    if low > high:
        raise ValueError(f'Rank {rank}: pre/post barriers have no common GPU clock offset')
    return [0, 0] if rank == 0 else [low, high]
