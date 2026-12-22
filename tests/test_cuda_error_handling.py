import os

import pytest
import torch


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA GPU required to exercise moonep._C CUDA error paths",
)


def test_cuda_driver_errors_raise_runtime_error_without_exiting():
    import moonep._C as C

    torch.cuda.init()
    fd = os.open("/dev/null", os.O_RDONLY)
    try:
        bad_shareable = torch.tensor([fd], dtype=torch.int64)
        with pytest.raises(RuntimeError, match=r"cuMemImportFromShareableHandle.*CUDA_ERROR_"):
            C.nvl_multicast_import(bad_shareable, False)
    finally:
        os.close(fd)

    with pytest.raises(RuntimeError, match=r"cuMemRelease.*CUDA_ERROR_INVALID_VALUE"):
        C.nvl_release_mem_handle(0)


def test_vmm_alloc_map_and_partial_map_failure_unwind():
    import moonep._C as C

    torch.cuda.init()
    keepalive, shareable, mem_handle = C.nvl_dist_alloc([1024, 1024], torch.float32, False)
    fd = int(shareable.item())
    try:
        mapped = C.nvl_dist_map(
            [1024, 1024],
            torch.float32,
            torch.tensor([fd], dtype=torch.int64),
            0,
            1,
            False,
        )
        mapped.fill_(3.25)
        torch.cuda.synchronize()
        assert torch.allclose(keepalive, torch.full_like(keepalive, 3.25))

        bad_fd = os.open("/dev/null", os.O_RDONLY)
        try:
            with pytest.raises(RuntimeError, match=r"cuMemImportFromShareableHandle"):
                C.nvl_dist_map(
                    [1024, 1024],
                    torch.float32,
                    torch.tensor([fd, bad_fd], dtype=torch.int64),
                    0,
                    2,
                    False,
                )
        finally:
            os.close(bad_fd)

        # Verify VMM operations remain healthy after partial-failure unwind.
        remapped = C.nvl_dist_map(
            [1024, 1024],
            torch.float32,
            torch.tensor([fd], dtype=torch.int64),
            0,
            1,
            False,
        )
        assert torch.allclose(remapped, torch.full_like(remapped, 3.25))
        del remapped
        del mapped
    finally:
        os.close(fd)

    C.nvl_release_mem_handle(mem_handle)
    del keepalive
    torch.cuda.synchronize()
