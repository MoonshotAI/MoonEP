"""RDMA placement, frame schedules, token routing and the on-device planning solver."""

import pytest
import torch

from moonep.planning.planner import supported
from moonep.planning import allocate_planning_outputs, ceil_div, RdmaPlan
from tests.rdma_planning_reference import (
    fill_dedup,
    fill_rdma_routes,
    materialize_transfers,
    plan_prefetch,
    planning_tables,
    route_tokens,
    validate_allocation,
)


def test_rdma_planning_kernel_sm_budget(monkeypatch):
    from types import SimpleNamespace
    from moonep.planning.dsl_common import PlanShape
    from moonep.planning.fused import RdmaPlanningKernel

    device_sms = 136  # Synthetic limit between the two default grid sizes.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _dev: SimpleNamespace(multi_processor_count=device_sms, shared_memory_per_block_optin=227 * 1024),
    )

    for ranks, width, budget, expected in (
        (64, 8, 16, 16),
        (64, 8, 24, 24),
        (128, 64, 24, 24),
        (128, 64, 33, 33),
        (64, 8, 64, 64),
        (4, 2, device_sms, device_sms),
        (4, 2, 4, 4),
        (128, 64, None, 128),
        (512, 64, None, device_sms),
    ):
        shape = RdmaPlanningKernel(ranks, width, max(ranks, 128), 65536, False,
                                   routing=(65536, 8, 131072, 128), num_sms=budget)
        assert shape.ctas == shape.tokens.ctas == expected
        assert 2 <= shape.solve_stage.ctas == shape.tokens.solver_blocks < expected

    assert PlanShape(128, 64, 896, 1024, False).ctas == 128
    assert PlanShape(512, 64, 4096, 1024, False).ctas == device_sms
    with pytest.raises(ValueError, match="at least 4 CTAs"):
        RdmaPlanningKernel(4, 2, 8, 64, False, routing=(64, 2, 128, 8), num_sms=3)


def test_planning_smem_limits_histograms_and_concurrent_domains(monkeypatch):
    from types import SimpleNamespace
    from moonep.planning.fused import RdmaPlanningKernel

    def properties(device):
        return SimpleNamespace(shared_memory_per_block_optin=(232448, 101376)[device])

    monkeypatch.setattr(torch.cuda, 'get_device_properties', properties)
    single = RdmaPlanningKernel(1, 1, 2048, 16384, False, routing=(16384, 8, 16384, 1),
                                num_sms=16, device_index=1)
    assert (single.T, 4 * single.smem_words) == (256, 65568)
    with pytest.raises(ValueError, match='shared memory'):
        RdmaPlanningKernel(4, 4, 4096, 64, False, routing=(64, 1, 64, 1), num_sms=16, device_index=1)
    opts = dict(routing=(131072, 16, 131072, 1), num_sms=16, gin_teams=7)
    for device, threads, domains in ((0, 512, 4), (1, 256, 3)):
        large = RdmaPlanningKernel(128, 8, 2048, 131072, False, device_index=device, **opts)
        assert large.T == large.tokens.T == large.solve_stage.T == threads
        # E=1024 permits 512 threads on both GPUs, but four copies of
        # domain_words would exceed the smaller GPU's per-block budget.
        small = RdmaPlanningKernel(128, 8, 1024, 131072, False, device_index=device, **opts)
        assert small.T == 512 and small.solve_stage.dpb == domains
        for kernel in (large, small):
            assert 4 * kernel.smem_words <= properties(device).shared_memory_per_block_optin - 1024


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA planner workspace')
def test_planning_route_workspace_matches_compilation_on_small_smem(monkeypatch):
    from types import SimpleNamespace
    from moonep.planning import fused, planner

    device = torch.cuda.current_device()
    transport = SimpleNamespace(device=device, world_size=128, lsa_size=8, lsa_multimem_enabled=False)
    routing = (131072, 16, 131072, 1)
    monkeypatch.setattr(torch.cuda, 'get_device_properties',
                        lambda index: SimpleNamespace(shared_memory_per_block_optin=101376 if index == device else 232448))
    monkeypatch.setattr(planner, 'RdmaHistogram', lambda *a, **kw: None)
    op = planner.RdmaPlanner(transport, 2048, 131072, routing=routing, num_sms=16)
    monkeypatch.setattr(fused, 'compile_kernel', lambda kernel, *args: kernel)
    # Bypass the JIT cache so this probe cannot replace a compiled collective.
    kernel = fused.compile_plan.__wrapped__(128, 8, 2048, 131072, 7, False, device, (*routing, ()), num_sms=16)
    assert kernel.T == 256
    assert op.route_workspace.numel() == kernel.tokens.words
    assert op.workspace.numel() == kernel.words


# Placement and physical frame schedules.
@pytest.mark.parametrize('ranks,domain,epn', [(4, 2, 2), (8, 2, 3), (64, 8, 14), (128, 64, 7)])
@pytest.mark.parametrize('seed', [0, 1, 5])
def test_conservation_capacity_and_shards(ranks, domain, epn, seed):
    generator = torch.Generator().manual_seed(seed)
    counts = torch.bincount(torch.randint(ranks*epn, (ranks*128,), generator=generator), minlength=ranks*epn)
    counts[:epn] += counts[epn:2*epn]
    counts[epn:2*epn] = 0
    plan = plan_prefetch(counts, ranks, domain)
    assert torch.equal(plan.allocation.sum(0), counts)
    assert (plan.allocation.sum(1) == 128).all()
    assert torch.equal(plan.experts_to_copy, validate_allocation(counts, plan.allocation, domain, 128))
    assert plan.two_stage.dtype == torch.int32 and plan.two_stage.shape == (ranks*epn,)
    crossing = torch.zeros(ranks*epn, dtype=torch.bool)
    for e, flag in enumerate(plan.two_stage.tolist()):
        assert flag in (0, 1)
        owner = e // epn
        targets = torch.nonzero(plan.allocation[:, e]).flatten().tolist()
        targets = [r for r in targets if r != owner]
        if not targets:
            assert flag == 0
        elif any(r // domain != owner // domain for r in targets):
            crossing[e] = True
            assert flag == 0
        elif len(targets) == 1:
            assert flag == 0
        else:
            assert flag in (0, 1)
    # Unaligned payload plus small chunks exercises rounded tails and offsets.
    transfers = materialize_transfers(plan, 257, chunk_bytes=64)
    scratch = [torch.full((transfers.scratch_bytes,), -1, dtype=torch.int32) for _ in range(ranks)]
    weights = torch.arange(ranks*epn*257, dtype=torch.int32).reshape(ranks, epn*257)
    pools = [torch.full((epn*257,), -7, dtype=torch.int32) for _ in range(ranks)]
    receive = torch.zeros_like(transfers.receive_counts)
    traffic = torch.zeros((4, ranks), dtype=torch.int64)
    for rank, rows in enumerate(transfers.scatter):
        for owner, src, dst, n in rows.tolist():
            assert owner//domain == rank//domain
            scratch[rank][dst:dst+n] = weights[owner, src:src+n]
            if owner != rank:
                traffic[0, owner] += n
                traffic[1, rank] += n
    for rank, rows in enumerate(transfers.put):
        for peer, src, dst, n in rows.tolist():
            assert peer//domain != rank//domain
            assert peer%domain == rank%domain
            scratch[peer][dst:dst+n] = scratch[rank][src:src+n]
            receive[peer, rank//domain] += 1
            traffic[2, rank] += n
            traffic[3, peer] += n
    for rank, rows in enumerate(transfers.direct):
        for owner, src, dst, n in rows.tolist():
            assert owner != rank and owner//domain == rank//domain
            pools[rank][dst:dst+n] = weights[owner, src:src+n]
            traffic[0, owner] += n
            traffic[1, rank] += n
    for rank, rows in enumerate(transfers.gather):
        for peer, src, dst, n in rows.tolist():
            assert peer//domain == rank//domain
            expert = plan.experts_to_copy[rank,dst//257]
            source = scratch[peer] if crossing[expert] else pools[peer]
            pools[rank][dst:dst+n] = source[src:src+n]
            if peer != rank:
                traffic[0, peer] += n
                traffic[1, rank] += n
        for slot, expert in enumerate(plan.experts_to_copy[rank].tolist()):
            got = pools[rank][slot*257:(slot+1)*257]
            if expert < 0:
                assert (got == -7).all()
            else:
                assert torch.equal(got, weights.flatten()[expert*257:(expert+1)*257])
    assert torch.equal(receive, transfers.receive_counts)
    assert torch.equal(traffic, transfers.traffic_bytes)


@pytest.mark.parametrize("tokens", [0, 3])
def test_no_work_has_no_shards_or_descriptors(tokens):
    plan = plan_prefetch([tokens]*8, 4, 2)
    transfer = materialize_transfers(plan, 31)
    assert (plan.two_stage == 0).all()
    assert not transfer.traffic_bytes.any()
    assert not transfer.receive_counts.any()
    assert all(len(rows) == 0 for rows in transfer.scatter + transfer.put + transfer.gather + transfer.direct)


def test_reject_invalid_plan():
    with pytest.raises(ValueError):
        plan_prefetch([1, 2, 3], 2, 1)
    with pytest.raises(ValueError):
        plan_prefetch([1.5, 2.5], 2, 1)
    plan = plan_prefetch([4, 0, 0, 0], 4, 2)
    plan.two_stage[0] = 1
    with pytest.raises(ValueError, match='cross-domain expert'):
        materialize_transfers(plan, 512)

    from dataclasses import replace
    for malformed in (plan.two_stage.long(), plan.two_stage.reshape(-1, 1)):
        with pytest.raises(ValueError, match=r'int32 \[E\]'):
            materialize_transfers(replace(plan, two_stage=malformed), 512)
    for bad in (-1, 2):
        plan.two_stage[0] = bad
        with pytest.raises(ValueError, match='invalid two_stage'):
            materialize_transfers(plan, 512)
    idle = plan_prefetch([1]*4, 4, 2)
    idle.two_stage[0] = 1
    with pytest.raises(ValueError, match='unused expert'):
        materialize_transfers(idle, 512)
    single_local = plan_prefetch([2, 0, 1, 1], 4, 2)
    single_local.two_stage[0] = 1
    with pytest.raises(ValueError, match='single-recipient local expert'):
        materialize_transfers(single_local, 512)


def test_frame_schedule_matches_physical_transfers():
    from moonep.planning import HOME, FOREIGN, OWNER, REPLICA, LOCAL_FORWARD
    plan=plan_prefetch([64,0,0,0,64,0,0,0],8,2)
    host=materialize_transfers(plan,257,chunk_bytes=64)
    R,E=plan.allocation.shape
    T,D,L=host.frames,R//host.domain_size,host.domain_size
    epn=E//R
    sent=set()
    for rank in range(R):
        schedule=host.schedule(rank)
        roles={role:schedule['queue'][role,:int(schedule['prefix'][role,-1])].tolist()
               for role in (HOME,FOREIGN,OWNER,REPLICA,LOCAL_FORWARD)}
        assert not schedule['prefix'][REPLICA].any()  # Reserved queue row.
        for role,tasks in roles.items():
            assert len(tasks)==len(set(tasks))
            if role != OWNER:
                assert tasks==sorted(tasks,key=lambda task:(task%T,task//T))
        expected={role:[] for role in roles}
        domain=rank//L
        for frame in range(T):
            for e in range(E):
                task=e*T+frame
                home=e//epn//L
                source=int(host.relays[task,home])
                here=int(host.relays[task,domain])
                staged = int(host.direct_peer[task]) < 0
                if not staged:
                    assert host.positions[task,home,0] == -1
                    if source==rank and rank!=e//epn and host.peer_counts[e,domain]>1:
                        expected[LOCAL_FORWARD].append(task)
                if source==rank and staged: expected[HOME].append(task)
                if here==rank and home!=domain: expected[FOREIGN].append(task)
                if e//epn==rank and source>=0: expected[OWNER].append(task)
                if source>=0:
                    for d in range(D):
                        peer=int(host.relays[task,d])
                        if peer>=0:
                            assert peer%L==source%L
        assert sorted(roles[OWNER]) == sorted(expected[OWNER])
        for role in (HOME, FOREIGN, REPLICA, LOCAL_FORWARD):
            assert roles[role] == expected[role]
        for task in roles[HOME]:
            e,frame=divmod(task,T)
            cell=int(host.positions[task,domain,0])
            assert (rank,cell) not in sent
            sent.add((rank,cell))
            assert 0<=cell<host.frame_capacity


@pytest.mark.parametrize('domain,frames', [(9, 126), (4, 17), (4, 3), (1, 5)])
@pytest.mark.parametrize('with_local', [False, True])
def test_owner_rail_interleave_preserves_protocol_and_local_work(domain,frames,with_local):
    from moonep.planning import RailPlan, HOME, FOREIGN, OWNER
    ranks,experts=2*domain,4*domain
    allocation=torch.zeros((ranks,experts),dtype=torch.int64)
    allocation[domain,0]=1
    if with_local:
        allocation[0,1]=1
        # For domain=1 this expert remains on its owner, so no local copy.
        if domain>1:
            allocation[1,1]=1
    copies = validate_allocation(allocation.sum(0), allocation, domain, 2)
    two_stage = torch.zeros((experts,), dtype=torch.int32)
    plan = RailPlan(allocation, copies, two_stage, domain)
    host=materialize_transfers(plan,frames*64-3,chunk_bytes=64)
    schedule=host.schedule(0)
    count=int(schedule['prefix'][OWNER,-1])
    tasks=schedule['queue'][OWNER,:count].tolist()
    original=sorted(tasks,key=lambda t:(t%frames,t//frames))
    assert len(tasks)==len(set(tasks)) and sorted(tasks)==sorted(original)
    network=[t for t in tasks if t//frames==0]
    active=sorted(set(int(host.relays[t,0]) for t in network))
    # Every active rail gets a frame before any receives its second frame.
    assert [int(host.relays[t,0]) for t in network[:len(active)]] == active
    for rail in active:
        actual=[t for t in network if int(host.relays[t,0])==rail]
        assert actual==[t for t in original if t//frames==0 and int(host.relays[t,0])==rail]
    # The scanning CTAs get a dense range in both phases. Local-only entries
    # in this fixture use one rail and retain their frame order.
    assert tasks == network + [t for t in original if t//frames != 0]
    if domain==9 and not with_local:
        assert len(set(int(host.relays[t,0]) for t in tasks[:32]))==9
        assert len(set(int(host.relays[t,0]) for t in original[:32]))==3
    # GIN counts signals in queue order; reordering these queues would change
    # which frame each signal publishes, even if the task sets stayed equal.
    for rank in range(ranks):
        sched=host.schedule(rank)
        for role in (HOME,FOREIGN):
            seq=sched['queue'][role,:int(sched['prefix'][role,-1])].tolist()
            assert seq==sorted(seq,key=lambda t:(t%frames,t//frames))


@pytest.mark.parametrize('domains', [1, 2])
def test_local_multicast_feeds_every_relay_in_the_first_cta_wave(domains):
    from moonep.planning import RailPlan, OWNER
    ranks, experts, frames = 4*domains, 16*domains, 126
    allocation = torch.zeros((ranks, experts), dtype=torch.int64)
    allocation[:4, 0] = 1
    if domains == 2:
        allocation[4, 0] = 1
    copies = validate_allocation(allocation.sum(0), allocation, 4, 1)
    two_stage = torch.zeros((experts,), dtype=torch.int32)
    if domains == 1:
        two_stage[0] = 1
    plan = RailPlan(allocation, copies, two_stage, 4)
    host = materialize_transfers(plan, frames*64, chunk_bytes=64)
    schedule = host.schedule(0)
    tasks = schedule['queue'][OWNER, :frames].tolist()
    assert sorted(tasks) == list(range(frames))
    # The final relay must not wait for the first three waves of 32 CTAs.
    first_wave = [int(host.relays[t, 0]) for t in tasks[:32]]
    active_relays = list(range(1, 4)) if domains == 1 else list(range(4))
    counts = [first_wave.count(r) for r in active_relays]
    assert counts == ([11, 11, 10] if domains == 1 else [8, 8, 8, 8])
    for relay in active_relays:
        selected = [t for t in tasks if int(host.relays[t, 0]) == relay]
        assert selected == sorted(selected)


@pytest.mark.parametrize('domain', [2, 4])
def test_terminal_frames_keep_routes_and_compact_gather(domain):
    from tests.prefetch_plan_reference import terminal_plan
    from moonep.planning import HOME, OWNER, REPLICA
    plan = terminal_plan(domain, mixed=True)
    original = {k: v.clone() for k,v in vars(plan).items() if isinstance(v,torch.Tensor)}
    host = materialize_transfers(plan, 257, chunk_bytes=64)
    expected = {0: [1]*5, 1: [1]*5, 2: [1]*5, 4: [0]*5,
                5: [0]*5, 8: [3]*5, 12: [2]*5}
    if domain == 4:
        expected.update({3: [1, 1, 2, 2, 2], 6: [1]*5})
    for expert in range(16):
        assert host.direct_peer[expert*5:(expert+1)*5].tolist() == expected.get(expert,[-1]*5)
    for key,value in original.items():
        assert torch.equal(getattr(plan,key),value), key
    for rank in range(4):
        schedule=host.schedule(rank)
        queues={role:schedule['queue'][role,:int(schedule['prefix'][role,-1])].tolist()
                for role in (HOME,OWNER,REPLICA)}
        assert all(int(host.direct_peer[t]) < 0 for t in queues[HOME]+queues[REPLICA])
        for task in torch.where(host.direct_peer==rank)[0].tolist():
            owner=task//5//4
            sent=host.schedule(owner)
            assert task in sent['queue'][OWNER,:int(sent['prefix'][OWNER,-1])].tolist()
    # A local-only plan still has a live NCCL window but reserves no payload frames.
    chain=terminal_plan(domain,mixed=False,chain=True)
    transfer=materialize_transfers(chain,126*512,chunk_bytes=512)
    assert transfer.frame_capacity == 0 and transfer.scratch_bytes == 16
    assert not any(len(edges) for edges in transfer.scatter+transfer.put+transfer.gather)
    queue=transfer.schedule(1)
    tasks=queue['queue'][OWNER,:int(queue['prefix'][OWNER,-1])].tolist()
    assert tasks==list(range(4*126,5*126))
    assert all(tasks[cta::32] for cta in range(32))


# Token conservation and reciprocal dispatch/combine descriptors.
@pytest.mark.parametrize('R,L,S,K,epn', [(4,1,3,8,2), (4,2,65,8,2), (64,8,3,8,14), (128,64,3,16,7)])
def test_route_conservation_and_transport_tables(R,L,S,K,epn):
    E, N, padding = R*epn, S*K, 8
    NvS = (N+(padding-1)*2*epn+padding-1)//padding*padding
    generator = torch.Generator().manual_seed(317)
    routes = torch.randint(E, (R,S,K), generator=generator)
    counts = torch.stack([torch.bincount(x.flatten(), minlength=E) for x in routes])
    ref = plan_prefetch(counts.sum(0), R, L)
    offsets, ends, zeros = planning_tables(ref.allocation, ref.experts_to_copy, padding)
    dst = torch.stack([route_tokens(routes[r], counts, ref.allocation, offsets, r, L, NvS) for r in range(R)])
    raw = torch.where(dst >= 0, dst, -dst-1).long()
    assert len(torch.unique(raw)) == R*N
    for r in range(R):
        received = raw//NvS == r
        actual = torch.bincount(routes.flatten()[received.flatten()], minlength=E)
        assert torch.equal(actual, ref.allocation[r])
        assert int(ends[r,-1]) <= NvS
    # Every receive descriptor must equal the matching sender's compact record.
    C, D = 8, R//L
    T = (S+C-1)//C
    plans=[]
    for rank in range(R):
        ctx=dict(R=R,E=E,S=S,K=K,NvS=NvS,meta_buf=torch.empty(0,dtype=torch.int32))
        plan,_=allocate_planning_outputs(ctx)
        plan.dst.copy_(dst[rank])
        object.__setattr__(plan,'rdma',RdmaPlan(L,C,
            torch.empty((D-1,S),dtype=torch.int8),
            torch.empty((D-1,C,T,K),dtype=torch.int32),torch.empty((D-1,C),dtype=torch.int32),
            torch.empty((D,C,T),dtype=torch.uint8)))
        fill_dedup(plan,dst,rank)
        fill_rdma_routes(plan,dst,rank)
        plans.append(plan)
        groups,loffs=plan.dup_groups,plan.dup_loffs
        for primary,begin,n in groups[:int(plan.dup_counts[0])].tolist():
            # Primary and duplicates refer to the same source token, different choices.
            slots=torch.cat((torch.tensor([primary]),loffs[begin:begin+n]))+rank*NvS
            inputs=torch.nonzero((raw[:,:,None]==slots).any(2))
            assert len(set((int(src),int(i)//K) for src,i in inputs))==1
    for rank,plan in enumerate(plans):
        for d in range(D):
            if d==rank//L:
                continue
            peer=d*L+rank%L
            sendpart=d-int(d>rank//L)
            recvpart=rank//L-int(rank//L>d)
            channels = torch.arange(S) % C
            live = plan.rdma.send_index[sendpart] >= 0
            assert torch.equal(torch.bincount(channels[live], minlength=C), plans[peer].rdma.recv_counts[recvpart])
            for token,index in enumerate(plan.rdma.send_index[sendpart].tolist()):
                if index>=0:
                    channel,row=token%C,index
                    record=plans[peer].rdma.recv_routes[recvpart,channel,row]
                    assert torch.equal(record,dst[rank].reshape(S,K)[token])


def test_copy_table_compacts_sorted_prefixes_and_enforces_slots():
    allocation = torch.zeros(4, 8, dtype=torch.int64)
    allocation[0, [6, 1, 2]] = 1
    allocation[2, [4, 1]] = 1
    copies = validate_allocation(allocation.sum(0), allocation, 2, capacity=4)
    assert copies.dtype == torch.int32
    assert copies.tolist() == [[2, 6], [-1, -1], [1, -1], [-1, -1]]
    allocation[0, 4] = 1
    with pytest.raises(ValueError, match='extra expert slots'):
        validate_allocation(allocation.sum(0), allocation, 2, capacity=4)


def test_whole_domain_deficit_uses_one_shipment():
    # The first domain has four excess tokens, the second needs four, and the
    # third has only a local imbalance. A single crossing label covers the cut.
    counts = [5, 1, 18, 2, 1, 14, 3, 0, 14, 0, 4, 4]
    plan = plan_prefetch(counts, 6, 2, capacity=11)
    sources = torch.arange(len(counts)) // 4
    imports = (plan.allocation.view(3, 2, -1).sum(1) > 0) & (sources != torch.arange(3)[:, None])
    assert imports.sum(1).tolist() == [0, 1, 0]
    assert (plan.allocation.sum(1) == 11).all()


def test_slot_limited_receipts_preserve_settled_receiver():
    counts = [1, 11, 20, 9, 1, 0]
    plan = plan_prefetch(counts, 6, 2, capacity=7)
    assert torch.equal(plan.allocation.sum(0), torch.tensor(counts))
    assert (plan.allocation.sum(1) == 7).all()
    assert plan.allocation[5].tolist() == [0, 0, 7, 0, 0, 0]
    assert (plan.experts_to_copy >= 0).sum(1).max() == 1


def test_uncontended_fanout_keeps_receiver_rails():
    from tests.prefetch_heuristic import local_two_stage

    allocation = torch.zeros(8, 16, dtype=torch.int64)
    allocation[1:3, 0] = 1
    copies = validate_allocation(allocation.sum(0), allocation, 4, 1)
    assert local_two_stage(copies, 4)[0].item() == 1


@pytest.mark.parametrize('busy_receiver', [False, True], ids=['shared-by-recipients', 'owner-fanout'])
def test_local_fanout_matches_offline_modes_and_traffic(busy_receiver):
    from tests.prefetch_heuristic import local_two_stage
    from moonep.planning import RailPlan
    from tests.planning_test_utils import make_plan

    ranks, width, slots = 10, 5, 4
    allocation = torch.zeros(ranks, ranks * slots, dtype=torch.int64)
    allocation[5:9, 20] = 1  # Owner 5 keeps some tokens. Only ranks 6, 7, 8 are recipients.
    allocation[[0, 9], 24] = 1  # Rank 6 exports to its own domain and a foreign domain.
    allocation[5, 28] = 1  # A single local recipient gets a direct copy.
    if busy_receiver:
        allocation[9, 25:28] = 1  # Rank 6 now writes four weights of its own.

    counts = allocation.sum(0)
    capacity = int(allocation.sum(1).max())
    two_stage = [False] * len(counts)
    two_stage[20] = not busy_receiver
    case = dict(counts=counts.tolist(), ranks=ranks, domain=width, capacity=capacity)
    reference = make_plan(case['counts'], allocation.tolist(), width, two_stage, capacity)
    copies = validate_allocation(counts, allocation, width, capacity)
    flags = local_two_stage(copies, width)
    assert flags[20].item() == (0 if busy_receiver else 1)
    assert flags[24].item() == 0
    assert flags[28].item() == 0
    plan = RailPlan(allocation, copies, flags, width)
    frames = 15  # Both the three-way local split and the five crossing rails divide exactly.
    transfers = materialize_transfers(plan, frames * 64, chunk_bytes=64)
    expected_bytes = [[n * frames * 64 // d for n, d in row] for row in reference['traffic']]
    assert transfers.traffic_bytes.tolist() == expected_bytes
    relays = transfers.relays.view(len(counts), frames, -1)[20, :, 1]
    assert relays.tolist() == ([5] * frames if busy_receiver else [6] * 5 + [7] * 5 + [8] * 5)


@pytest.mark.parametrize('frames,expected', [(3, [1, 2, 5]), (9, [0, 0, 1, 2, 3, 3, 4, 4, 5])])
def test_equal_rail_frame_boundaries_round_ties_to_even(frames, expected):
    from moonep.planning import RailPlan
    allocation = torch.zeros((12, 12), dtype=torch.int64)
    allocation[6, 0] = 1
    copies = validate_allocation(allocation.sum(0), allocation, 6, 1)
    two_stage = torch.zeros((12,), dtype=torch.int32)
    transfers = materialize_transfers(RailPlan(allocation, copies, two_stage, 6), frames*64, chunk_bytes=64)
    assert transfers.relays[:frames, 0].tolist() == expected
    assert transfers.relays[:frames, 1].tolist() == [r+6 for r in expected]


@pytest.mark.parametrize("world", [2, 3])
def test_single_domain_regimes_match_available_recipients(world):
    from moonep.planning.frame_schedule import FrameSchedule
    from tests.planning_test_utils import _validate_reference, single_domain_regime_plans

    epn = 3
    layout = FrameSchedule(world, world, world * epn, 4, 4, 128)
    plans = single_domain_regime_plans(world, epn)
    expected = {"unicast_fan1", "empty"}
    if world >= 3:
        expected.update({"two_stage_1", "two_stage_0", "mixed_dual_role"})
    assert {name for name, _ in plans} == expected
    for _, plan in plans:
        _validate_reference(plan, layout)


def test_build_frame_tables_validates_explicit_plan_before_gpu_launch():
    import types
    from moonep.planning.frame_schedule import FrameSchedule
    from moonep.planning import RailPlan
    from tests.planning_test_utils import build_frame_tables

    layout = FrameSchedule(4, 2, 8, 4, 4, 128)
    transport = types.SimpleNamespace(rank=0, device=0)
    plan = plan_prefetch([4, 0, 0, 0, 0, 0, 0, 0], 4, 2)

    bad_cross = plan.clone()
    bad_cross.two_stage[0] = 1
    with pytest.raises(ValueError, match='local-only multi-recipient'):
        build_frame_tables(bad_cross, layout, transport)

    bad_flag = plan.clone()
    bad_flag.two_stage[0] = 2
    with pytest.raises(ValueError, match='0 or 1'):
        build_frame_tables(bad_flag, layout, transport)

    bad_domain = RailPlan(plan.allocation, plan.experts_to_copy, plan.two_stage, 4)
    with pytest.raises(ValueError, match='domain size'):
        build_frame_tables(bad_domain, layout, transport)

    bad_self = plan.clone()
    bad_self.experts_to_copy[0, 0] = 0
    with pytest.raises(ValueError, match='onto its owner'):
        build_frame_tables(bad_self, layout, transport)

    bad_dup = plan.clone()
    bad_dup.experts_to_copy[1, :] = torch.tensor([0, 0], dtype=torch.int32)
    with pytest.raises(ValueError, match='duplicate expert'):
        build_frame_tables(bad_dup, layout, transport)

    bad_hole = plan.clone()
    bad_hole.experts_to_copy[1, :] = torch.tensor([-1, 0], dtype=torch.int32)
    with pytest.raises(ValueError, match='pack active slots'):
        build_frame_tables(bad_hole, layout, transport)

    bad_oob = plan.clone()
    bad_oob.experts_to_copy[1, 0] = 8
    with pytest.raises(ValueError, match=r'\[0, E\)'):
        build_frame_tables(bad_oob, layout, transport)


def test_standalone_launch_rejects_mismatched_frame_geometry_before_gpu_work():
    import types
    from moonep.planning.frame_schedule import FrameSchedule
    from moonep.rdma_prefetch import PrefetchFrames, RdmaPrefetch
    from moonep.rdma_grad_reduce import ReduceFrames, RdmaGradReduce

    layout_a = FrameSchedule(4, 2, 8, 4, 4, 192)
    layout_b = FrameSchedule(4, 2, 8, 8, 4, 192)
    called = []

    prefetch = object.__new__(RdmaPrefetch)
    prefetch.frame_layout = layout_a
    prefetch.paged = False
    prefetch.transport = types.SimpleNamespace(device=0)
    prefetch.payload = types.SimpleNamespace(_rdma_sources=lambda *a, **kw: called.append('sources'))
    prefetch.native = lambda *a, **kw: called.append('native')

    wrong_t = PrefetchFrames((), (layout_b.R, layout_b.G, layout_b.E, layout_b.T), 0)
    with pytest.raises(ValueError, match='geometry'):
        prefetch.launch(wrong_t, (), ())
    wrong_dev = PrefetchFrames((), (layout_a.R, layout_a.G, layout_a.E, layout_a.T), 1)
    with pytest.raises(ValueError, match='cuda:0'):
        prefetch.launch(wrong_dev, (), ())
    with pytest.raises(ValueError, match='geometry'):
        prefetch.launch('not-frames', (), ())

    reduce_op = object.__new__(RdmaGradReduce)
    reduce_op.frame_layout = layout_a
    reduce_op.transport = types.SimpleNamespace(device=0)
    reduce_op.native = lambda *a, **kw: called.append('reduce_native')
    wrong_reduce_t = ReduceFrames((), (layout_b.R, layout_b.G, layout_b.E, layout_b.T), 0)
    with pytest.raises(ValueError, match='geometry'):
        reduce_op._launch_validated(wrong_reduce_t, (), ())
    assert not called


def test_placement_shape_limits():
    assert supported(512, 4096, 64, (2**31 - 1) // 512)
    assert not supported(513, 513, 1, 1)
    assert not supported(1, 4097, 1, 1)
    assert not supported(512, 4096, 64, 2**31 // 512)
    assert not supported(512, 4095, 64, 1)


def test_rdma_planning_kernel_shape_invariants():
    from moonep.planning.fused import RdmaPlanningKernel

    with pytest.raises(ValueError, match="gin_teams"):
        RdmaPlanningKernel(64, 8, 896, 131072, True, routing=(131072, 16, 131072, 1, ()), gin_teams=8)
    ok = RdmaPlanningKernel(64, 8, 896, 131072, True, routing=(131072, 16, 131072, 1, ()), gin_teams=7)
    assert ok.gin_teams == 7
    tiny = RdmaPlanningKernel(4, 2, 4, 8, False, routing=(8, 1, 256, 1, ()), gin_teams=1)
    assert tiny.smem_words >= tiny.W * 128


import functools


@functools.lru_cache(None)
def _compile_solver_probe(ranks, width, experts, capacity):
    import cutlass
    import cutlass.cute as cute
    import cutlass.utils as utils
    from cutlass import Int32, Int64
    from cutlass.cute.runtime import make_ptr
    from cuda.bindings import driver as cuda
    from moonep._common import grid_sync
    from moonep.planning.dsl_common import CROSS, FAN, NQ, matrix, write_rank_slots
    from moonep.planning.dsl_rails import RailStages

    class _SolverProbe(RailStages):
        @cute.jit
        def read_count(self, base, network, epoch, e):
            return cute.make_tensor(base, cute.make_layout(self.E))[e]

        @cute.jit
        def __call__(self, src, quotas, gp, p, bar, ap, cp, two_stage_p, stream):
            self.kernel(src, quotas, gp, p, bar, ap, cp, two_stage_p).launch(
                grid=(self.ctas, 1, 1), block=(self.T, 1, 1),
                smem=4 * self.smem_words, cooperative=True, stream=stream,
            )

        @cute.kernel
        def kernel(self, src_p, qp, gp, p, bar, ap, cp, two_stage_p):
            tid, bid = cute.arch.thread_idx()[0], cute.arch.block_idx()[0]
            quotas = cute.make_tensor(qp, cute.make_layout(self.R))
            global_counts = cute.make_tensor(gp, cute.make_layout(self.E))
            state = self.placement_state(p)
            rd, ed, bd, q, ids, amounts, ctrl = state
            slots = matrix(ap, 0, self.R, 2 * self.S)
            copies = matrix(cp, 0, self.R, self.S)
            two_stage = cute.make_tensor(two_stage_p, cute.make_layout(self.E))
            sp = utils.SmemAllocator().allocate_array(Int32, self.smem_words)
            if bid != 0:
                for e in cutlass.range((bid - 1) * self.T + tid, self.E, (self.ctas - 1) * self.T):
                    ed[FAN, e] = 0
                    ed[CROSS, e] = 0
            for r in cutlass.range(bid * self.W + cute.arch.warp_idx(), self.R, self.ctas * self.W):
                self.owner_stats(rd, ed, global_counts, r, Int32(0), Int64(0), src_p, quotas)
            grid_sync(bar, Int32(self.ctas), tid)
            if bid == 0:
                self.prepare(sp, rd, ed, bd, q, ctrl)
                if ctrl[NQ] < 0:
                    self.domain_quotas(sp, rd, ed, bd, q, ctrl)
            grid_sync(bar, Int32(self.ctas), tid)
            self.finish_placement(sp, bar, state)
            warp, lane = cute.arch.warp_idx(), cute.arch.lane_idx()
            for r in cutlass.range(bid * self.W + warp, self.R, self.ctas * self.W):
                write_rank_slots(rd, ed, ids, amounts, slots[r, None], copies[r, None], r, lane, self.S)
            grid_sync(bar, Int32(self.ctas), tid)
            self.rails(sp, copies, two_stage, p)

    probe = _SolverProbe(ranks, width, experts, capacity, False)
    i32 = make_ptr(Int32, 0, cute.AddressSpace.gmem, assumed_align=4)
    return probe, cute.compile(probe, *(i32,) * 8, cuda.CUstream(0))


def _solve_placement_on_device(counts, ranks, width, capacity, quotas=None):
    """Single-GPU test harness for the CuTe DSL placement & rail stages."""
    import cutlass.cute as cute
    from cutlass import Int32
    from cutlass.cute.runtime import make_ptr
    from cuda.bindings import driver as cuda
    from moonep.planning import RailPlan

    if counts.ndim == 2:
        counts = counts.sum(0, dtype=torch.int32)
    experts = counts.shape[-1]
    probe, native = _compile_solver_probe(ranks, width, experts, capacity)
    device = counts.device
    if quotas is None:
        quotas_t = torch.full((ranks,), capacity, dtype=torch.int32, device=device)
    else:
        quotas_t = torch.as_tensor(quotas, dtype=torch.int32, device=device).contiguous()
    plan = RailPlan.device_plan(torch.empty((ranks, experts // ranks), dtype=torch.int32, device=device), width)
    workspace = torch.empty(probe.words, dtype=torch.int32, device=device)
    barrier = torch.zeros(4, dtype=torch.int32, device=device)
    global_counts = torch.empty(experts, dtype=torch.int32, device=device)
    ptr = lambda t: make_ptr(Int32, t.data_ptr(), cute.AddressSpace.gmem, assumed_align=4)
    native(ptr(counts), ptr(quotas_t), ptr(global_counts), ptr(workspace), ptr(barrier),
           ptr(plan.slot_counts), ptr(plan.experts_to_copy), ptr(plan.two_stage),
           cuda.CUstream(torch.cuda.current_stream(device).cuda_stream))
    return plan


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA placement solver")
def test_device_solver_large_expert_counts():
    # Exercise the port budget and export selection using histograms only.
    ranks, width, capacity = 128, 8, 10_000_000
    counts = torch.zeros(2 * ranks, dtype=torch.int32)
    counts[:2] = torch.tensor([1_160_000_000, 120_000_000])
    # Here the first two experts cover the surplus. Allowing a third port
    # would change which expert fills the next domain's small deficit.
    small_deficit = torch.zeros_like(counts)
    small_deficit[:4] = torch.tensor([1_100_000_000, 90_000_000, 10_000_000, 5_000_000])
    small_deficit[16:32:2] = capacity
    small_deficit[16] = 5_000_000
    for histogram in (counts, small_deficit):
        ref = plan_prefetch(histogram, ranks, width, capacity)
        plan = _solve_placement_on_device(histogram.cuda(), ranks, width, capacity)
        for name in ("allocation", "experts_to_copy", "two_stage"):
            assert torch.equal(getattr(plan, name).cpu(), getattr(ref, name)), name


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA placement solver")
@pytest.mark.parametrize(
    "ranks,width,slots",
    [(4, 1, 2), (4, 2, 2), (12, 3, 3), (96, 2, 3), (64, 8, 14), (64, 32, 14),
     (128, 64, 7), (128, 64, 8), (130, 65, 8),
     (64, 8, 1), (64, 8, 15), (16, 8, 17), (8, 2, 32), (4, 2, 65), (8, 8, 112), (2, 1, 512),
     (257, 1, 8), (512, 64, 8), (512, 512, 8), (1, 1, 4096)],
)
def test_device_solver(ranks, width, slots):
    capacity = 1024
    g = torch.Generator().manual_seed(1234)

    def check(matrix):
        ref = plan_prefetch(matrix.long().sum(0), ranks, width, capacity)
        plan = _solve_placement_on_device(matrix.cuda(), ranks, width, capacity)
        for name in ("allocation", "experts_to_copy", "two_stage"):
            actual, expected = getattr(plan, name).cpu(), getattr(ref, name)
            assert actual.dtype == expected.dtype
            assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8)), name

    for k in range(7):
        # Partial fill, repeated stock sizes, empty ranks, and one hot owner.
        src = torch.randint(ranks * slots, (ranks, capacity), generator=g)
        if k == 0:
            src.zero_()
        if k == 1:
            src.remainder_(slots)
        if k == 2:
            src[:, ::2].remainder_(slots)
        if k == 3:
            src = src[:, : capacity // 2]
        if k == 4:
            src = src[:, :0]
        if k == 6:
            # Tied stocks require many labels to satisfy a single domain quota.
            owner = torch.arange(ranks) % max(1, ranks // 2)
            src = owner[:, None] * slots + torch.arange(capacity) % slots
        check(torch.stack([x.bincount(minlength=ranks * slots).int() for x in src]))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA placement solver")
@pytest.mark.parametrize(
    "ranks,width,slots",
    [(4, 2, 2), (8, 4, 4), (64, 8, 14), (64, 64, 14), (128, 64, 7), (130, 65, 8), (512, 64, 8), (257, 1, 8)],
)
def test_device_solver_heterogeneous_quotas(ranks, width, slots):
    base = 1024
    g = torch.Generator().manual_seed(2026)
    max_add = base // (ranks - 1)

    def make_quotas(slow_ranks, drop_frac, *, same_domain=True, headroom=0):
        q = [base + headroom] * ranks
        for sr in slow_ranks:
            if same_domain and width > 1:
                dom = sr // width
                peers = [r for r in range(dom * width, (dom + 1) * width) if r not in slow_ranks]
            else:
                peers = [r for r in range(ranks) if r not in slow_ranks]
            max_drop = min(base, len(peers) * max(0, max_add - headroom))
            drop = min(int(round(base * drop_frac)), max_drop)
            q[sr] = base - drop
            if peers and drop > 0:
                add, rem = divmod(drop, len(peers))
                for i, p in enumerate(peers):
                    q[p] += add + (1 if i < rem else 0)
        assert (ranks - 1) * max(q) <= ranks * base
        return q

    scenarios = [
        make_quotas([0], 0.2, same_domain=True),
        make_quotas([0], 0.5, same_domain=False),
        # Largest integer reduction for one slow rank without headroom.
        [base - max_add * (ranks - 1)] + [base + max_add] * (ranks - 1),
        # Uniform headroom across all ranks (1.25x N) to save redundant-expert traffic.
        [base + base // 4] * ranks,
        # Single slow GPU (down to 0) + uniform headroom across remaining ranks.
        [0] + [base + max_add + base // 4] * (ranks - 1),
    ]
    if ranks >= 4:
        # Two slow ranks at the integer limit for global redistribution without headroom.
        total_drop = (ranks - 2) * max_add
        q_multi = [base + max_add] * ranks
        q_multi[0] = base - total_drop // 2
        q_multi[ranks - 1] = base - (total_drop - total_drop // 2)
        assert (ranks - 1) * max(q_multi) <= sum(q_multi)
        scenarios.append(q_multi)

    max_cap = max(max(q) for q in scenarios)
    # Test both balanced (exact base tokens per rank) and mildly biased routing histograms.
    balanced = torch.full((ranks, slots), base // slots, dtype=torch.int32)
    balanced[:, : base % slots] += 1
    balanced = balanced.reshape(-1)
    src_rand = torch.randint(ranks * slots, (ranks * base,), generator=g)
    biased = src_rand.bincount(minlength=ranks * slots).int()
    biased[:slots] += biased[slots : 2 * slots] // 2
    biased[slots : 2 * slots] -= biased[slots : 2 * slots] // 2

    for counts in (balanced, biased):
        for quotas in scenarios:
            ref = plan_prefetch(counts.long(), ranks, width, max_cap, quotas=quotas)
            plan = _solve_placement_on_device(counts.cuda(), ranks, width, max_cap, quotas=quotas)
            for name in ("allocation", "experts_to_copy", "two_stage"):
                actual, expected = getattr(plan, name).cpu(), getattr(ref, name)
                assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8)), (
                    ranks, width, slots, quotas[:4], name
                )
            assert torch.equal(plan.allocation.cpu().sum(0), counts.long())
            assert (plan.allocation.cpu().sum(1) <= torch.tensor(quotas, dtype=torch.int64)).all()
            # Verify prefetch optimality on single slow rank with balanced routing and same-domain transfer.
            if counts is balanced and width >= 8 and quotas == scenarios[0]:
                assert int(plan.two_stage.sum().item()) == 0
                assert int((plan.experts_to_copy >= 0).sum(dim=1).max().item()) <= 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA placement solver")
def test_device_solver_commit_boundary_and_rejects_infeasible_quotas():
    """Verify out-of-bound quotas are rejected while exact-boundary cases settle via Level-1 commit."""
    # Out-of-bound quotas: (R - 1) * q_max = 3 * 40 = 120 > 40 = sum(quotas).
    counts_bad = torch.tensor([10, 10, 10, 10], dtype=torch.int32)
    with pytest.raises(ValueError, match=r"\(R - 1\) \* max\(quotas\)"):
        plan_prefetch(counts_bad.long(), 4, 2, 40, quotas=[0, 0, 0, 40])

    # Exact boundary (R - 1) * q_max == T and partial-fill T < sum(quotas) stress cases
    # (including S=1 and multi-domain configurations that exercise commit() rollback).
    cases = [
        # (ranks, width, counts, quotas)
        (4, 2, [10, 10, 10, 0], [0, 10, 10, 10]),
        (4, 2, [5, 5, 5, 5, 5, 5, 0, 0], [0, 10, 10, 10]),
        # Partial fill T = 18 < 30 = sum(quotas) with heterogeneous quotas at exact boundary.
        (4, 2, [6, 6, 6, 0], [0, 10, 10, 10]),
        (8, 2, [7] * 7 + [0], [0] + [7] * 7),
        (8, 4, [5, 2, 5, 2, 5, 2, 5, 2, 5, 2, 5, 2, 5, 2, 0, 0], [0] + [7] * 7),
        # Multi-slow boundary: k=2 slow ranks, sum(alpha_i) = (8-2)/(8-1) = 6/7.
        (8, 2, [14] * 4 + [0] * 4, [4, 4, 8, 8, 8, 8, 8, 8]),
        # Explicitly triggers LENGTH > S (= 1) overflow into commit() rollback at exact boundary.
        (4, 4, [11, 11, 8, 0], [0, 10, 10, 10]),
        (4, 2, [11, 11, 8, 0], [0, 10, 10, 10]),
    ]
    for ranks, width, raw_counts, quotas in cases:
        counts = torch.tensor(raw_counts, dtype=torch.int32)
        cap = max(quotas)
        ref = plan_prefetch(counts.long(), ranks, width, cap, quotas=quotas)
        plan = _solve_placement_on_device(counts.cuda(), ranks, width, cap, quotas=quotas)
        assert torch.equal(plan.allocation.cpu(), ref.allocation)
        assert torch.equal(plan.experts_to_copy.cpu(), ref.experts_to_copy)
        assert torch.equal(plan.two_stage.cpu(), ref.two_stage)
        assert torch.equal(plan.allocation.cpu().sum(0), counts.long())
        assert (plan.allocation.cpu().sum(1) <= torch.tensor(quotas, dtype=torch.int64)).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA placement solver")
def test_chain_head_uses_final_export_label():
    # The exporting chain changes its quota label from expert 5 to expert 7.
    # Rank 1's incoming receipt must observe that choice after binding.
    counts = torch.tensor([2, 4, 4, 5, 5, 6, 2, 4], dtype=torch.int32)
    plan = _solve_placement_on_device(counts.cuda(), 4, 2, 8).cpu()
    reference = plan_prefetch(counts, 4, 2, 8)
    assert plan.experts_to_copy[1, 0].item() == 7
    assert torch.equal(plan.experts_to_copy, reference.experts_to_copy)
    assert torch.equal(plan.allocation, reference.allocation)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA placement solver")
def test_single_label_fallback_preserves_order():
    # Case 1: immediate fallback (no single-label payment executed) on a wide shard.
    counts = torch.zeros(8 * 512, dtype=torch.int32)
    counts[:512] = 1
    for r in range(2, 8):
        counts[r * 512] = 256
    plan = _solve_placement_on_device(counts.cuda(), 8, 4, 256).cpu()
    reference = plan_prefetch(counts, 8, 4, 256)
    assert torch.equal(plan.experts_to_copy, reference.experts_to_copy)
    assert torch.equal(plan.allocation, reference.allocation)

    # Case 2: fallback after one single-label payment changes donor label order.
    counts2 = torch.zeros(8 * 8, dtype=torch.int32)
    counts2[0:5] = torch.tensor([12, 5, 5, 5, 5], dtype=torch.int32)
    counts2[8] = 10
    counts2[16] = 6
    for r in range(3, 8):
        counts2[r * 8] = 16
    plan2 = _solve_placement_on_device(counts2.cuda(), 8, 4, 16).cpu()
    reference2 = plan_prefetch(counts2, 8, 4, 16)
    assert torch.equal(plan2.experts_to_copy, reference2.experts_to_copy)
    assert torch.equal(plan2.allocation, reference2.allocation)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA rail policy")
@pytest.mark.parametrize("ranks,width,slots", [(128, 64, 4), (512, 512, 8)])
def test_owner_fanout_tie_across_mask_words(ranks, width, slots):
    import cutlass.cute as cute
    import cutlass.utils as utils
    from cutlass import Int32
    from cutlass.cute.runtime import make_ptr
    from cuda.bindings import driver as cuda

    from moonep.planning.dsl_rails import RailStages
    from tests.prefetch_heuristic import local_two_stage

    class RailProbe(RailStages):
        @cute.jit
        def __call__(self, copies, two_stage, workspace, stream):
            self.kernel(copies, two_stage, workspace).launch(
                grid=(self.ctas, 1, 1), block=(self.T, 1, 1), smem=self.smem_words * 4, stream=stream
            )

        @cute.kernel
        def kernel(self, copies, two_stage, workspace):
            scratch = utils.SmemAllocator().allocate_array(Int32, self.smem_words)
            table = cute.make_tensor(copies, cute.make_layout((self.R, self.S), stride=(self.S, 1)))
            self.rails(scratch, table, cute.make_tensor(two_stage, cute.make_layout(self.E)), workspace)

    experts = ranks * slots
    table = torch.full((ranks, slots), -1, dtype=torch.int32)
    # Two fanouts tie at owner load 4. Moving the lower-ID expert charges the
    # owner and relieves both recipients, so the second fanout must stay shared.
    # The first and last recipient use different bitmap words, up to word 15.
    start = ranks - width
    first, last = start + 31, ranks - 1
    expert, crossing = (start + 34) * slots, (start + 6) * slots
    table[first, :2] = torch.tensor([expert, expert + 1])
    table[last, :3] = torch.tensor([crossing, expert, expert + 1])
    table[start, :4] = torch.tensor([first * slots, first * slots + 1, last * slots, last * slots + 1])
    if start > 0:
        table[0, 0] = crossing
    copies = table.cuda()
    two_stage = torch.empty(experts, device=copies.device, dtype=torch.int32)

    def ptr(t):
        return make_ptr(Int32, t.data_ptr(), cute.AddressSpace.gmem, assumed_align=4)

    stream = cuda.CUstream(torch.cuda.current_stream().cuda_stream)
    probe = RailProbe(ranks, width, experts, 128, False)
    workspace = torch.empty(probe.words, device=copies.device, dtype=torch.int32)
    kernel = cute.compile(probe, ptr(copies), ptr(two_stage), ptr(workspace), stream)
    for case, expected_first, expected_second in (("owner", 0, 1), ("two_stage", 1, 1), ("empty", 0, 0)):
        if case == "two_stage":
            table[start, 3] = -1  # Only one recipient still reaches the peak.
        if case == "empty":
            table.fill_(-1)
        copies.copy_(table)
        kernel(ptr(copies), ptr(two_stage), ptr(workspace), stream)
        actual = two_stage.cpu()
        assert actual[expert].item() == expected_first
        assert actual[expert + 1].item() == expected_second
        assert actual[crossing].item() == 0
        assert torch.equal(actual, local_two_stage(table, width))


@pytest.mark.rdma_smoke
class TestDistributedPlanning:
    """Four-rank planning and CUDA Graph replay under torchrun."""

    @pytest.mark.parametrize("slots", [4, 65])
    def test_distributed_fresh_plan(self, two_rank_domains, slots):
        """Replay fresh planning, weighted dispatch/combine and prefetch as one changing graph."""
        from moonep import Buffer, ExpertPool, ExpertSpec
        from moonep.planning import launch_planning
        from tests.kernel_test_utils import (
            assert_all_ranks, assert_tensor_equal_all_ranks, graph_checks_all_ranks, graph_kernel_grids,
        )
        from tests.rdma_planning_reference import launch_planning as reference

        rank, ranks = two_rank_domains
        if ranks != 4:
            pytest.skip("requires two two-rank NCCL LSA teams")
        tokens, k, padding = 131, 3, 4
        experts = ranks * slots
        # With 132 channels for 131 tokens, the last packing warp has no token
        # but must still join frame-table publication on every fresh invocation.
        num_sms = 33
        intermediate = 8192
        buf = Buffer(tokens, 128, k, experts, ranks, num_sms=num_sms, token_padding=padding,
                     weight=ExpertSpec.from_gate_shape("mxfp4", (intermediate, 128 // 2)), grad=None,
                     scale=ExpertSpec(torch.float32, (1,4), (1,4), (1,8)),
                     num_contexts=5, explicitly_destroy=True)
        ctx = buf._require_ctx()
        # A non-contiguous routing view must also remain device-only during capture.
        routes = torch.empty((k, tokens), device='cuda', dtype=torch.int32).T
        hist = torch.empty(experts, device='cuda', dtype=torch.int32)
        hidden = torch.empty((tokens, 128), device='cuda', dtype=torch.bfloat16)
        weights = torch.empty((tokens, k), device='cuda', dtype=torch.float32)
        arg, bindings = {}, []
        for name, shape in zip(('gate', 'up', 'down'), ctx['rdma_prefetch'].payload.shapes, strict=True):
            local = torch.empty((slots, *shape), dtype=torch.uint8, device='cuda')
            pool = ExpertPool(local.shape, local.dtype)
            bindings.append((local, pool))
            arg['local_' + name + '_weight'] = local
            arg[name + '_prefetch_buffer'] = pool
        for name, size in zip(('gate', 'up', 'down'), (4, 4, 8), strict=True):
            local = torch.empty((slots, 1, size), dtype=torch.float32, device='cuda')
            pool = ExpertPool(local.shape, local.dtype)
            bindings.append((local, pool))
            arg['local_' + name + '_scale'] = local
            arg[name + '_scale_prefetch_buffer'] = pool

        def fill(epoch):
            gen = torch.Generator().manual_seed(126 + epoch * ranks + rank)
            x = torch.randint(experts, (tokens, k), generator=gen, dtype=torch.int32)
            if slots > 32 and epoch == 3:
                # Rank 1's empty owner row receives more than a warp of distinct
                # experts from rank 0, with padding on both sides of slot 32.
                owner = 0 if rank == 1 else rank
                x = torch.arange(tokens * k, dtype=torch.int32).view(tokens, k) % slots + owner * slots
            elif epoch % 4 == 0:
                x.zero_()
            elif epoch % 4 == 1:
                x = x % slots + rank * slots
            elif epoch % 4 == 2:
                x[::2] %= slots
            routes.copy_(x)
            hist.copy_(x.flatten().bincount(minlength=experts))
            hidden.copy_(torch.randint(-8, 9, hidden.shape, generator=gen))
            weights.copy_(torch.rand(weights.shape, generator=gen))
            for p, (local, pool) in enumerate(bindings):
                values = (torch.arange(slots, device='cuda') + rank * slots + epoch * 7 + p) % 251
                local.copy_(values[:, None, None])
                pool.local.fill_(251)

        def sequence():
            h, w, ends, plan = buf.dispatch(hidden, weights, routes, hist, zero_copy=True,
                                            router_weights_zero_copy=True)
            y, rw, _ = buf.combine(plan, h, w, zero_copy=True, router_weights_zero_copy=True)
            buf.prefetch_weight(plan, **arg)
            return ends, plan, y, rw

        def groups(plan):
            ng, _ = plan.dup_counts.tolist()
            data = plan.dup_loffs.tolist()
            return sorted((p, data[start:start + n]) for p, start, n in plan.dup_groups[:ng].tolist())

        graph = None
        try:
            fill(0)
            _, first, _, _ = sequence()
            first_two_stage = first.rail.two_stage.cpu()
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph(keep_graph=True)
            with torch.cuda.graph(graph):
                ends, plan, y, rw = sequence()
            with graph_checks_all_ranks(rank, ranks, "fresh RDMA plan graph"):
                grids = graph_kernel_grids(graph)
                assert len(grids) == 8
                max_sms = torch.cuda.get_device_properties(ctx['device']).multi_processor_count
                assert ctx['num_sms_dedup'] == max_sms
                prefetch_symbol, = ctx['rdma_prefetch'].native.kernel_info
                sync_nodes = prefetch_nodes = 0
                comm_grids = {}
                dedup_grids = {}
                for name, grid in grids:
                    is_dedup = False
                    for kernel in (b"DispatchEpilogueKernel", b"CombinePrologueKernel"):
                        if kernel in name:
                            dedup_grids[kernel] = grid
                            is_dedup = True
                    if not is_dedup:
                        assert grid <= num_sms
                    if b"InterRankSyncKernel" in name:
                        sync_nodes += 1
                    if name == prefetch_symbol.encode():
                        prefetch_nodes += 1
                        comm_grids[b"RdmaPrefetchKernel"] = grid
                    for kernel in (b"RdmaPlanningKernel", b"RdmaDispatchKernel", b"RdmaCombineKernel"):
                        if kernel in name:
                            comm_grids[kernel] = grid
                assert sync_nodes == 2  # One before fresh planning, one before combine.
                assert comm_grids == {
                    b"RdmaPlanningKernel": num_sms,
                    b"RdmaDispatchKernel": num_sms,
                    b"RdmaCombineKernel": num_sms,
                    b"RdmaPrefetchKernel": num_sms,
                }
                assert dedup_grids == {b"DispatchEpilogueKernel": max_sms, b"CombinePrologueKernel": max_sms}
                assert prefetch_nodes == 1
                assert set(plan.rdma.frames) == {7}
                graph.instantiate()
            ref, ref_ends = allocate_planning_outputs(ctx)
            ref = ctx['rdma_dispatch'].make_plan(ref)
            for epoch in range(6):
                fill(epoch)
                if rank == epoch % ranks:
                    torch.cuda._sleep(100000)
                graph.replay()
                reference(ctx, routes, hist, ref_ends, ref)
                assert_tensor_equal_all_ranks("primary_loffs", plan.primary_loffs, ref.primary_loffs, rank, ranks)
                for a, b in ((ends, ref_ends), (plan.dst, ref.dst), (plan.zero_fill_ranges, ref.zero_fill_ranges),
                             (plan.experts_to_copy, ref.experts_to_copy),
                             (plan.rail.allocation, ref.rail.allocation), (plan.rail.two_stage, ref.rail.two_stage),
                             (plan.rdma.send_index, ref.rdma.send_index),
                             (plan.rdma.recv_counts, ref.rdma.recv_counts)):
                    assert torch.equal(a.cpu().view(torch.uint8), b.cpu().view(torch.uint8))
                if slots > 32 and epoch == 3:
                    assert (ref.experts_to_copy[1] >= 0).sum().item() > 32
                assert groups(plan) == groups(ref)
                assert torch.equal(first.rail.two_stage.cpu(), first_two_stage)
                valid = torch.arange(plan.rdma.recv_routes.shape[2], device='cuda') < ref.rdma.recv_counts[:, :, None]
                assert torch.equal(plan.rdma.recv_routes[valid], ref.rdma.recv_routes[valid])
                assert torch.equal(plan.rdma.combine_counts[:-1][valid], ref.rdma.combine_counts[:-1][valid])
                local = torch.arange(plan.rdma.channels, device='cuda')[:, None] + (
                    torch.arange(plan.rdma.combine_counts.shape[-1], device='cuda') * plan.rdma.channels)
                assert torch.equal(plan.rdma.combine_counts[-1][local < tokens], ref.rdma.combine_counts[-1][local < tokens])
                assert torch.equal(y, hidden * k) and torch.equal(rw, weights)
                for p, (_, pool) in enumerate(bindings):
                    for slot, e in enumerate(ref.rail.experts_to_copy[rank].tolist()):
                        assert (pool.local[slot] == ((e + epoch * 7 + p) % 251 if e >= 0 else 251)).all()
                if epoch == 0:
                    ready, ready_ends = allocate_planning_outputs(ctx)
                    ready = ctx['rdma_dispatch'].make_plan(ready)
                    prefetch_tables = (ready.rail.two_stage, *ready.rdma.frame_tensors())
                    for table in prefetch_tables:
                        table.fill_(-1)
                    launch_planning(ctx, routes, hist, ready_ends, ready)
                    # Planning completes packet routing. Fresh dispatch owns all prefetch tables.
                    assert torch.equal(ready.dst, ref.dst) and torch.equal(ready_ends, ref_ends)
                    assert torch.equal(ready.zero_fill_ranges, ref.zero_fill_ranges)
                    assert torch.equal(ready.rail.allocation.cpu(), ref.rail.allocation)
                    assert all((table == -1).all().item() for table in prefetch_tables)
                    ctx['rdma_dispatch'].launch(hidden, None, ready, build_plan=True)
                    assert torch.equal(ready.dst, ref.dst) and torch.equal(ready.rail.two_stage.cpu(), ref.rail.two_stage)
                    for layout in ctx['rdma_dispatch'].frame_layouts.values():
                        weighted = layout.views(plan.rdma.frames[layout.T], plan.rdma.frame_targets)
                        unweighted = layout.views(ready.rdma.frames[layout.T], ready.rdma.frame_targets)
                        nonempty = weighted['totals'][:2].sum()
                        torch.distributed.all_reduce(nonempty)
                        assert nonempty.item() > 0
                        ok = torch.equal(weighted['totals'], unweighted['totals'])
                        detail = "" if ok else (
                            f"T={layout.T} totals mismatch: "
                            f"{unweighted['totals'].tolist()} != {weighted['totals'].tolist()}"
                        )
                        if ok:
                            for role in (0, 1, 3, 4):
                                start = layout.queue_offsets[role]
                                end = start + int(weighted['totals'][role])
                                if not torch.equal(weighted['queue'][3*start:3*end], unweighted['queue'][3*start:3*end]):
                                    ok = False
                                    detail = f"T={layout.T} role={role} queue mismatch (count={end - start})"
                                    break
                        assert_all_ranks(ok, rank, ranks, "unweighted_prefetch_frames", detail)
        finally:
            if graph is not None:
                graph.reset()
            buf.destroy()

    def test_large_expert_routes(self, rdma_comm):
        from moonep import Buffer, ExpertSpec
        from tests.kernel_test_utils import assert_tensor_equal_all_ranks

        rank, ranks, width = rdma_comm.rank, rdma_comm.nranks, rdma_comm.team_lsa.n_ranks
        if 4096 % ranks or ranks == width or (ranks == 4 and width != 2):
            pytest.skip("requires equal expert shards and multiple NCCL domains")
        experts, tokens, k, padding = 4096, 33, 8, 4
        slots = experts // ranks
        buf = Buffer(tokens, 128, k, experts, ranks, num_sms=4, token_padding=padding,
                     weight=ExpertSpec.from_gate_shape(torch.bfloat16, (128, 128)), grad=None,
                     num_contexts=5, explicitly_destroy=True)
        graph = None
        try:
            ctx = buf._require_ctx()
            hidden = torch.zeros((tokens, 128), device='cuda', dtype=torch.bfloat16)
            routes = torch.zeros((tokens, k), dtype=torch.int32, device='cuda')
            local = routes.flatten().bincount(minlength=experts).int()
            buf.dispatch(hidden, None, routes, local, zero_copy=True)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                _, _, ends, plan = buf.dispatch(hidden, None, routes, local, zero_copy=True)

            source = torch.arange(ranks)[:, None, None]
            choice = torch.arange(tokens * k).reshape(tokens, k)
            # Rotate ownership, then give every rank a copy of the final expert.
            # The last replay restores distinct owners after the full-fanout epoch.
            rotated = ((source + ranks // 2 + 1) % ranks) * slots + choice % slots
            for batch in (rotated, torch.full_like(rotated, experts - 1), rotated.flip(0)):
                counts = torch.stack([row.flatten().bincount(minlength=experts) for row in batch])
                routes.copy_(batch[rank])
                local.copy_(counts[rank])
                graph.replay()
                ref = plan_prefetch(counts.sum(0), ranks, width, tokens * k)
                offsets, stops, zeros = planning_tables(ref.allocation, ref.experts_to_copy, padding)
                expected = route_tokens(batch[rank], counts, ref.allocation, offsets, rank, width, ctx['NvS'])
                for name, actual, reference in (
                    ("dst", plan.dst, expected), ("cu_seqlens", ends, stops[rank]),
                    ("zero_fill", plan.zero_fill_ranges, zeros[rank]),
                    ("experts_to_copy", plan.experts_to_copy, ref.experts_to_copy),
                    ("allocation", plan.rail.allocation, ref.allocation),
                    ("two_stage", plan.rail.two_stage, ref.two_stage),
                ):
                    assert_tensor_equal_all_ranks(name, actual, reference, rank, ranks)
        finally:
            if graph is not None:
                graph.reset()
            buf.destroy()

    def test_native_rail_topology(self, rdma_comm):
        from nccl.bindings import nccl as nccl_bindings
        from tests.kernel_test_utils import make_rdma_test_buffer

        width = rdma_comm.team_lsa.n_ranks
        buffer = make_rdma_test_buffer(rdma_comm.nranks, num_sms=4, num_contexts=1)
        try:
            transport = buffer._transport
            assert transport.lsa_size == width
            assert (transport.domain, transport.rail) == (rdma_comm.team_rail.rank, rdma_comm.team_lsa.rank)
            assert transport.enabled == (rdma_comm.n_lsa_teams > 1)
            if width == 1:
                assert not transport.lsa_multimem_enabled
            if transport.enabled:
                histogram = buffer._require_ctx()['rdma_planner'].histogram
                if width == 1:
                    assert not histogram.multicast
                for resource in (transport.device_resource, histogram.resource):
                    dev = nccl_bindings.DevComm.from_ptr(resource.ptr, readonly=True, owner=resource)
                    assert dev.gin_context_stride == width
            else:
                dev = nccl_bindings.DevComm.from_ptr(
                    transport.device_resource.ptr, readonly=True, owner=transport.device_resource
                )
                assert dev.gin_connection_count == 0
                assert not buffer.rdma_enabled and transport.num_contexts == 0
        finally:
            buffer.destroy()

    def test_histogram_close_after_async_planning(self, rdma_comm):
        from moonep.planning import launch_planning
        from tests.kernel_test_utils import assert_all_ranks, assert_tensor_equal_all_ranks, make_rdma_test_buffer

        rank, ranks = rdma_comm.rank, rdma_comm.nranks
        buffer = make_rdma_test_buffer(ranks, num_sms=4, num_contexts=1)
        try:
            ctx = buffer._require_ctx()
            planner = ctx['rdma_planner']
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                plan, ends = allocate_planning_outputs(ctx)
                routes = torch.empty(1, device='cuda', dtype=torch.int32)
                counts = torch.empty(ctx['E'], device='cuda', dtype=torch.int32)
                for step in range(3):
                    expert = (rank + step) % ctx['E']
                    routes.fill_(expert)
                    counts.zero_()
                    counts[expert] = 1
                    if step == 2 and rank == 0:
                        torch.cuda._sleep(2_000_000)
                    launch_planning(ctx, routes, counts, ends, plan)
                done = stream.record_event()

            # Retire from the original stream immediately after queuing reuse of the first bank.
            planner.close()
            assert_all_ranks(done.query(), rank, ranks, "histogram close waited for the planning stream")
            expected = ((torch.arange(ranks) + 2) % ctx['E']).bincount(minlength=ctx['E']).int()
            assert_tensor_equal_all_ranks("global_counts", planner.global_counts, expected, rank, ranks)
        finally:
            buffer.destroy()

    def test_multicast_integer_boundary(self, two_rank_domains):
        """Exercise exact integer reconstruction on both sides of the FP32 threshold."""
        import cutlass
        import cutlass.cute as cute
        from cutlass import Int32, Int64
        from moonep._launch import compile_kernel, fake_tensor
        from moonep.nccl_ffi import as_comm, as_window, fake_comm

        from moonep.planning.exchange import ExchangeLayout, HistogramExchange
        from moonep.planning.histogram import RdmaHistogram
        from tests.kernel_test_utils import make_rdma_test_buffer

        rank, ranks = two_rank_domains
        if ranks != 4:
            pytest.skip("requires two two-rank NCCL LSA teams")

        class _ExchangeProbe(HistogramExchange):
            def __init__(self, nranks, width, experts, capacity, multicast, gin_teams):
                self.R = nranks
                self.L = width
                self.D = nranks // width
                self.E = experts
                self.T = 256
                self.capacity = capacity
                self.multicast = multicast
                self.gin_teams = gin_teams
                self.exchange = ExchangeLayout(nranks, width, experts)

            @cute.jit
            def __call__(self, comm, window, src, dst, sequence, stream):
                self.kernel(as_comm(comm), as_window(window), src.iterator, dst.iterator, sequence.iterator).launch(
                    grid=(1, 1, 1), block=(self.T, 1, 1), stream=stream
                )

            @cute.kernel
            def kernel(self, comm, window, src, dst, sequence):
                tid = cute.arch.thread_idx()[0]
                network = (comm, window, sequence)
                seq = cute.make_tensor(sequence, cute.make_layout(1))
                epoch = seq[0] + Int64(1)
                counts = cute.make_tensor(src, cute.make_layout(self.E))
                output = cute.make_tensor(dst, cute.make_layout(self.E))
                self.exchange_counts(network, counts, epoch)
                cute.arch.sync_threads()
                base = self.result_base(window)
                for e in cutlass.range(tid, self.E, self.T):
                    output[e] = self.read_count(base, network, epoch, e)
                cute.arch.sync_threads()
                if tid == 0:
                    seq[0] = epoch
                self.flush_rail(comm)

        buffer = make_rdma_test_buffer(ranks, num_sms=4, num_contexts=1)
        histogram = None
        try:
            transport = buffer._transport
            assert transport.enabled and transport.lsa_size == 2
            histogram = RdmaHistogram(transport, 12)
            assert histogram.multicast == transport.comm.multimem_support
            # Domain 0 (ranks 0 and 1) sums across the 2**24 FP32 exactness boundary;
            # domain 1 (ranks 2 and 3) contributes 0 so every rank checks the same totals.
            if rank == 0:
                local = torch.tensor([2**23 - 1, 2**23 + 1, 2**23 + 3] * 4, device="cuda", dtype=torch.int32)
            elif rank == 1:
                local = torch.tensor([2**23 - 2, 2**23, 2**23 + 2] * 4, device="cuda", dtype=torch.int32)
            else:
                local = torch.zeros(12, device="cuda", dtype=torch.int32)
            out = torch.empty(12, device="cuda", dtype=torch.int32)
            expected = torch.tensor([2**24 - 3, 2**24 + 1, 2**24 + 5] * 4, dtype=torch.int32)

            i32 = fake_tensor(Int32, (12,), assumed_align=4)
            probe = _ExchangeProbe(ranks, transport.lsa_size, 12, 60_000_000, histogram.multicast, histogram.gin_teams)
            native = compile_kernel(probe, fake_comm(), Int64(0), i32, i32, fake_tensor(Int64, (1,)))
            native(histogram.comm_arg, histogram.buffer.window_handle, local, out, histogram.epoch)
            assert torch.equal(out.cpu(), expected)
        finally:
            if histogram is not None:
                histogram.close()
            buffer.destroy()

    @pytest.mark.parametrize("contexts", [1, 2])
    def test_shared_gin_contexts_multi_domain_replay(self, dist_env, rdma_comm, monkeypatch, contexts):
        """Cover three peers on one context and a 2+1 split across two contexts."""
        import nccl.core as nccl
        from moonep import Buffer, ExpertSpec
        from tests.kernel_test_utils import assert_tensor_equal_all_ranks

        rank, ranks = dist_env
        width = rdma_comm.team_lsa.n_ranks
        if ranks != 4 or width != 1:
            pytest.skip("requires four single-rank NCCL LSA domains")

        create_dev_comm = nccl.Communicator.create_dev_comm

        def allocate_contexts(comm, requirements):
            requirements.gin_context_count = contexts
            return create_dev_comm(comm, requirements)

        monkeypatch.setattr(nccl.Communicator, "create_dev_comm", allocate_contexts)
        tokens, k, experts = 16, 2, 16
        buf = Buffer(tokens, 128, k, experts, ranks, num_contexts=contexts, num_sms=4,
                     weight=ExpertSpec.from_gate_shape(torch.bfloat16, (128, 128)), grad=None,
                     explicitly_destroy=True)
        try:
            planner = buf._require_ctx()['rdma_planner']
            assert buf._transport.num_contexts == contexts
            assert planner.histogram.gin_teams == contexts
            hidden = torch.zeros((tokens, 128), device="cuda", dtype=torch.bfloat16)
            routes = torch.empty((tokens, k), device="cuda", dtype=torch.int32)
            hist = torch.empty(experts, device="cuda", dtype=torch.int32)
            for i in range(6):
                ids = torch.randint(experts, (ranks, tokens, k), generator=torch.Generator().manual_seed(100 + i),
                                    dtype=torch.int32)
                routes.copy_(ids[rank])
                hist.copy_(ids[rank].flatten().bincount(minlength=experts))
                if rank == i % ranks:
                    torch.cuda._sleep(100000)
                _, _, _, plan = buf.dispatch(hidden, topk_experts_sk=routes, tokens_per_expert=hist)
                torch.cuda.synchronize()
                expected_counts = ids.flatten().bincount(minlength=experts).int()
                assert_tensor_equal_all_ranks(f"round{i}.global_counts", planner.global_counts, expected_counts, rank, ranks)
                ref = plan_prefetch(expected_counts, ranks, width, tokens * k)
                assert_tensor_equal_all_ranks(f"round{i}.experts_to_copy", plan.experts_to_copy, ref.experts_to_copy, rank, ranks)
        finally:
            buf.destroy()

    @pytest.mark.parametrize("mode", ["same_domain", "headroom_xdom", "dynamic"])
    def test_distributed_heterogeneous_quotas_and_graph_replay(self, rdma_comm, mode):
        """Replay changing routes and quotas against the CPU planner on NVLink and RDMA."""
        from moonep import Buffer, ExpertPool, ExpertSpec
        from tests.kernel_test_utils import assert_tensor_equal_all_ranks
        from tests.rdma_planning_reference import launch_planning as reference

        rank, ranks = rdma_comm.rank, rdma_comm.nranks
        if ranks != 4 or (mode != "dynamic" and rdma_comm.team_lsa.n_ranks != 2):
            pytest.skip("requires four ranks and two-rank LSA teams for the static cases")
        tokens, k, slots, padding = 64, 2, 4, 1  # padding=1 also tests unconditional tail links zeroing!
        experts = ranks * slots
        N = tokens * k
        quota_input = max_quota = None
        if mode == "dynamic":
            quotas = None
            max_quota = ceil_div(ranks * N, ranks - 1)
            quota_input = torch.full((ranks,), N, dtype=torch.int32, device="cuda")
        elif mode == "same_domain":
            quotas = [N - N // 4, N + N // 4, N, N]
        else:
            quotas = [N - 32, N + 16, N + 16, N + 16]
        buf = Buffer(
            tokens, 128, k, experts, ranks, num_sms=4, token_padding=padding,
            token_quotas=quotas, max_token_quota=max_quota,
            weight=ExpertSpec.from_gate_shape(torch.bfloat16, (128, 128)), grad=None,
            num_contexts=5, explicitly_destroy=True,
        )
        graph = None
        try:
            ctx = buf._require_ctx()
            routes = torch.empty((tokens, k), device="cuda", dtype=torch.int32)
            hist = torch.empty(experts, device="cuda", dtype=torch.int32)
            hidden = torch.randn((tokens, 128), device="cuda", dtype=torch.bfloat16)
            weights = torch.rand((tokens, k), device="cuda", dtype=torch.float32)
            local_w = tuple(
                torch.full((slots, 128, 128), float(rank * 10 + i + 1), dtype=torch.bfloat16, device="cuda")
                for i in range(3)
            )
            pools = tuple(ExpertPool((slots, 128, 128), torch.bfloat16) for _ in range(3))
            buf.prepare_expert_pools(pools)

            gen = torch.Generator().manual_seed(909 + rank)
            routes.copy_(torch.randint(experts, (tokens, k), generator=gen, dtype=torch.int32))
            hist.copy_(routes.flatten().bincount(minlength=experts))

            def sequence():
                result = buf.dispatch(
                    hidden, weights, routes, hist, zero_copy=True, router_weights_zero_copy=True,
                    token_quotas=quota_input, async_finish=quota_input is not None,
                )
                if quota_input is not None:
                    result[-1].wait()
                h, w, ends_out, plan_out = result[:4]
                y_out, rw_out, _ = buf.combine(plan_out, h, w, zero_copy=True, router_weights_zero_copy=True)
                buf.prefetch_weight(
                    plan_out,
                    local_gate_weight=local_w[0], local_up_weight=local_w[1], local_down_weight=local_w[2],
                    gate_prefetch_buffer=pools[0], up_prefetch_buffer=pools[1], down_prefetch_buffer=pools[2],
                )
                return ends_out, plan_out, y_out, rw_out

            # Warmup all operators before CUDA graph capture.
            sequence()
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                ends, plan, y, rw = sequence()

            ref, ref_ends = allocate_planning_outputs(ctx)
            if buf.rdma_enabled:
                ref = ctx["rdma_dispatch"].make_plan(ref)
            ref_ctx = ctx
            target = torch.empty_like(quota_input) if quota_input is not None else None
            for step, slow_rank in enumerate((0, 2, None)):
                if quota_input is None or step != 1:
                    routes.copy_(torch.randint(experts, (tokens, k), generator=gen, dtype=torch.int32))
                    hist.copy_(routes.flatten().bincount(minlength=experts))
                for p in pools:
                    p.local.fill_(-1)
                # Move the zero-quota rank with identical top-k, then reset to uniform.
                # The replay must see the current stream's update without a host wait.
                if quota_input is not None:
                    target.fill_(max_quota if slow_rank is not None else N)
                    if slow_rank is not None:
                        target[slow_rank] = 0
                    quota_input.copy_(target)
                    ref_ctx = dict(ctx, rank_token_quotas=target)
                graph.replay()
                torch.cuda.synchronize()
                reference(ref_ctx, routes, hist, ref_ends, ref)
                assert_tensor_equal_all_ranks(f"step{step}.ends", ends, ref_ends, rank, ranks)
                assert_tensor_equal_all_ranks(f"step{step}.dst", plan.dst, ref.dst, rank, ranks)
                assert_tensor_equal_all_ranks(f"step{step}.etc", plan.experts_to_copy, ref.experts_to_copy, rank, ranks)
                assert_tensor_equal_all_ranks(f"step{step}.alloc", plan.rail.allocation, ref.rail.allocation, rank, ranks)
                assert_tensor_equal_all_ranks(f"step{step}.two_stage", plan.rail.two_stage, ref.rail.two_stage, rank, ranks)
                # Both routes return the same BF16 value, so doubling is exact.
                expected_y = (hidden.float() * k).to(torch.bfloat16)
                assert_tensor_equal_all_ranks(
                    f"step{step}.hidden", y.view(torch.uint8), expected_y.view(torch.uint8), rank, ranks
                )
                assert_tensor_equal_all_ranks(
                    f"step{step}.weights", rw.view(torch.uint8), weights.view(torch.uint8), rank, ranks
                )
                for i, pool in enumerate(pools):
                    for slot, ex in enumerate(ref.experts_to_copy[rank].tolist()):
                        if ex >= 0:
                            owner = ex // slots
                            expected = torch.full_like(pool.local[slot], float(owner * 10 + i + 1))
                            torch.testing.assert_close(pool.local[slot], expected, rtol=0, atol=0)
        finally:
            if graph is not None:
                graph.reset()
            buf.destroy()
