import os
import weakref
from contextlib import contextmanager

import torch
import torch.distributed as dist
from cuda.bindings import driver as cuda

from moonep._C import (
    get_vmm_granularity,
    nvl_dist_alloc,
    nvl_fabric_supported,
    nvl_release_mem_handle,
)

# How ExpertPool VMM allocations export shareable handles for local compute
# aliases. "auto" (the default) picks fabric handles when the group supports
# them, and POSIX fds otherwise; "fabric" / "fd" force one.
_HANDLE_TYPE_ENV = "MOONEP_MEM_HANDLE_TYPE"


def _require_nccl_group(group: dist.ProcessGroup | None) -> dist.ProcessGroup:
    if not (dist.is_available() and dist.is_initialized()):
        raise RuntimeError("torch.distributed process group must be initialized")
    resolved = dist.group.WORLD if group is None else group
    backend_cfg = dist.get_backend_config(resolved)
    cuda_backend = dist.BackendConfig(backend_cfg).device_backend_map.get("cuda")
    if cuda_backend != dist.Backend.NCCL:
        raise ValueError(
            "MoonEP requires a ProcessGroup with CUDA NCCL backend "
            f"(e.g. 'nccl' or 'cpu:gloo,cuda:nccl'), got {backend_cfg!r}"
        )
    return resolved


@contextmanager
def _collective_setup(group, operation):
    """Agree on the outcome of a setup phase before committing or starting the next one.

    Collectives inside the phase must already be ordered identically on every rank.
    """
    world = dist.get_world_size(group)
    # Reserve the status tensor before the operation (which can itself fail allocating).
    failed_rank = torch.full((), world, dtype=torch.int32, device="cuda")
    error = None
    try:
        yield
    except BaseException as exc:
        error = exc
        failed_rank.fill_(dist.get_rank(group))
    dist.all_reduce(failed_rank, op=dist.ReduceOp.MIN, group=group)
    first = failed_rank.item()
    if error is not None:
        raise error
    if first != world:
        raise RuntimeError(f"{operation} failed on EP rank {first}")


def _use_fabric_for_group(group: dist.ProcessGroup | None) -> bool:
    mode = os.environ.get(_HANDLE_TYPE_ENV, "auto").lower()
    assert mode in ("auto", "fabric", "fd"), (
        f"{_HANDLE_TYPE_ENV} must be one of auto/fabric/fd, got {mode!r}"
    )
    if mode == "fd":
        return False

    supported = bool(nvl_fabric_supported())
    world_size = (dist.get_world_size(group=group)
                  if dist.is_available() and dist.is_initialized() else 1)
    if world_size == 1:
        unsupported = [] if supported else [0]
    else:
        local = torch.tensor([supported], dtype=torch.uint8, device="cuda")
        gathered = torch.empty(world_size, dtype=torch.uint8, device="cuda")
        dist.all_gather_into_tensor(gathered, local, group=group)
        unsupported = (gathered == 0).nonzero().flatten().tolist()

    if mode == "fabric":
        assert not unsupported, (
            f"{_HANDLE_TYPE_ENV}=fabric, but fabric memory handles are "
            f"unsupported on group ranks {unsupported}."
        )
        return True

    return not unsupported


def pad_to_granularity(nbytes: int) -> int:
    """Round up nbytes to VMM granularity."""
    gran = get_vmm_granularity()
    return ((nbytes + gran - 1) // gran) * gran


def allocate_window(allocator, nbytes, device, *, granularity=None):
    """Allocate one independent, padded NCCL-compatible uint8 window on the current device."""
    if granularity is None:
        granularity = get_vmm_granularity()
    padded = (nbytes + granularity - 1) // granularity * granularity
    backing = allocator(padded)
    try:
        if (not isinstance(backing, torch.Tensor) or not backing.is_cuda or backing.device.index != device
                or backing.dtype != torch.uint8 or backing.ndim != 1 or not backing.is_contiguous()
                or backing.nbytes < padded or backing.nbytes % granularity or backing.data_ptr() % granularity):
            raise ValueError("allocator must return aligned, contiguous CUDA uint8 window storage")
        # NCCL applies the local mapping offset to every peer, even for rewrapped slices.
        status, base, _ = cuda.cuMemGetAddressRange(backing.data_ptr())
        if status != cuda.CUresult.CUDA_SUCCESS or int(base) != backing.data_ptr():
            raise ValueError("allocator must return storage starting at the CUDA mapping base")
        return backing
    finally:
        del backing


class ExpertPool:
    """Collectively allocate one rank's expert replica slots, before or after its Buffer.

    Pass the pool directly to Buffer.prefetch_weight or Buffer.reduce_grad. Local
    compute reads or writes ``local``, a contiguous tensor of the requested shape.
    Use the same allocation order, shape and dtype on all group ranks. A pool
    can be shared by multiple Buffers on the same group and device. ``group``
    must have a CUDA NCCL backend (CPU-only / ``gloo`` groups are not supported).

    Optional allocator(padded_bytes) supplies a fresh NCCL-compatible contiguous
    CUDA byte tensor at a mapping base on the current device. All ranks must
    supply an allocator or all omit it. Its owner manages any compute aliases.
    MoonEP holds a reference until all users of the pool have released it.
    """

    def __init__(self, shape, dtype: torch.dtype, group: dist.ProcessGroup | None = None, *, allocator=None):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Allocate expert pools before CUDA Graph capture")
        shape = torch.Size(shape)
        if not shape or any(d <= 0 for d in shape):
            raise ValueError("expert pool dimensions must be positive")
        self.group = _require_nccl_group(group)
        nbytes = shape.numel() * dtype.itemsize
        # Agree before the default path enters fabric discovery.
        mode = torch.full((), int(allocator is not None), dtype=torch.int32, device="cuda")
        dist.all_reduce(mode, group=self.group)
        if mode.item() not in (0, dist.get_world_size(self.group)):
            raise ValueError("all EP ranks must agree on whether to supply an allocator")
        if allocator is not None:
            self._handle = None
            backing = local = None
            try:
                with _collective_setup(self.group, "Allocate expert pool"):
                    backing = allocate_window(allocator, nbytes, torch.cuda.current_device())
                    local = backing[:nbytes].view(dtype).view(shape)
                self._backing, self.local = backing, local
                self.allocation_nbytes = backing.nbytes
            finally:
                # An exception traceback must not pin the successful peers' allocations.
                del backing, local
            return
        self._use_fabric = _use_fabric_for_group(self.group)
        payload, self._handle, owned = nvl_dist_alloc(
            [nbytes], torch.uint8, self._use_fabric, rdma_capable=True,
        )
        nvl_release_mem_handle(owned)
        if not self._use_fabric:
            weakref.finalize(self, os.close, int(self._handle.item()))
        # Register the original, fully padded mapping. Compute aliases only the payload.
        self.allocation_nbytes = payload.untyped_storage().nbytes()
        self._backing = payload.as_strided((self.allocation_nbytes,), (1,))
        self.local = payload.view(dtype).view(shape)

    @property
    def shareable_handle(self) -> torch.Tensor | int:
        """Borrow the local VMM allocation's fabric handle or POSIX fd for a compute alias."""
        if self._handle is None:
            raise RuntimeError("use the supplied allocator to alias externally allocated expert pools")
        return self._handle if self._use_fabric else int(self._handle.item())
