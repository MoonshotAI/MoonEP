import os

import pytest
import torch
import torch.distributed as dist


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "rdma_smoke: four-rank smoke tests for multi-domain communication",
    )


@pytest.fixture(autouse=True)
def cleanup_moonep_buffers():
    yield
    from tests.kernel_test_utils import destroy_active_buffers

    destroy_active_buffers()


@pytest.fixture(scope="session")
def dist_env():
    if "RANK" not in os.environ:
        pytest.skip("distributed kernel tests must be launched with torchrun")

    from tests.kernel_test_utils import local_device_index

    device = local_device_index()
    torch.cuda.set_device(device)
    if not dist.is_initialized():
        dist.init_process_group(backend="nccl", device_id=torch.device("cuda", device))
    rank = dist.get_rank()

    yield rank, dist.get_world_size()

    dist.barrier(device_ids=[device])
    if dist.is_initialized():
        dist.destroy_process_group()


@pytest.fixture(scope="session")
def rdma_comm(dist_env):
    """Query the LSA topology NCCL selected for this torchrun invocation."""
    import nccl.core as nccl

    rank, world = dist_env
    uid = [nccl.get_unique_id() if rank == 0 else None]
    dist.broadcast_object_list(uid, src=0)
    comm = nccl.Communicator.init(world, rank, uid[0], config=nccl.NCCLConfig(max_ctas=32))
    try:
        requested = int(os.environ.get("NCCL_LSA_TEAM_SIZE", 0))
        if requested:
            assert comm.team_lsa.n_ranks == requested, (comm.team_lsa, requested)
        yield comm
    finally:
        comm.destroy()


@pytest.fixture(scope="session")
def two_rank_domains(rdma_comm):
    if rdma_comm.n_lsa_teams < 2 or rdma_comm.team_lsa.n_ranks != 2:
        pytest.skip("requires two or more two-rank NCCL LSA teams")
    return rdma_comm.rank, rdma_comm.nranks
