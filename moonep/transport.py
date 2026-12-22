import ctypes
import math
import subprocess
import time
import weakref
from dataclasses import dataclass
from functools import cache

import torch
import torch.distributed as dist
import nccl.core as nccl
from nccl.bindings import nccl as nccl_bindings

from .buffer import _collective_setup, allocate_window, get_vmm_granularity
from .constants import RDMA_CHANNELS_PER_SM


REDUCE_SIGNALS = 8


@cache
def _default_gin_contexts() -> int:
    try:
        output = subprocess.check_output(["ibstat"], stderr=subprocess.DEVNULL, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return 65

    contexts = 65
    for line in output.splitlines():
        fields = line.split()
        if fields == [b"CA", b"type:", b"MT4131"]:  # ConnectX-8
            return 17
        if fields == [b"CA", b"type:", b"MT4129"]:  # ConnectX-7
            contexts = 33
    return contexts


def _allocated_gin_contexts(resource: nccl.DevCommResource) -> int:
    """Read NCCL's published ginContextCount field through a borrowed, read-only view."""
    return nccl_bindings.DevComm.from_ptr(resource.ptr, readonly=True, owner=resource).gin_context_count


def _usable_gin_contexts(requested: int | None, allocated: int) -> int:
    # NCCL 2.32.3 sizes indexed signal shadows before rounding the context
    # count up to a multiple of its GIN connection count.
    return min(requested or 0, allocated)


def _lsa_domain_size(comm: nccl.Communicator, expected: int | None = None) -> int:
    lsa = comm.team_lsa
    size = lsa.n_ranks
    if size <= 0 or comm.nranks % size or lsa.stride != 1 or lsa.rank != comm.rank % size:
        raise ValueError("MoonEP requires contiguous, equally sized NCCL LSA domains")
    if expected is not None and (not isinstance(expected, int) or expected != size):
        raise ValueError(
            f"expected {expected} ranks per domain, but NCCL reports LSA team size {size}. "
            "Set NCCL_LSA_TEAM_SIZE before launching workers to split a test domain."
        )
    return size


@dataclass(frozen=True)
class WindowTensor:
    window: "CommWindow"
    tensor: torch.Tensor
    offset: int

    @property
    def nbytes(self) -> int:
        return self.tensor.numel() * self.tensor.element_size()

    @property
    def window_handle(self):
        return self.window.handle


class CommWindow:
    def __init__(self, backing: torch.Tensor, handle, owner):
        self.backing = backing
        self._handle = handle
        self._owner = owner

    @property
    def is_valid(self) -> bool:
        return self._handle.is_valid

    @property
    def handle(self):
        if not self.is_valid:
            raise RuntimeError("MoonEP comm window has been unregistered")
        return self._handle.handle

    def bind(self, tensor: torch.Tensor) -> WindowTensor:
        """Bind a contiguous view of the registered virtual address range."""
        if not self._handle.is_valid:
            raise RuntimeError("MoonEP comm window has been unregistered")
        if tensor.device != self.backing.device or not tensor.is_contiguous():
            raise ValueError("window bindings must be contiguous tensors on the window's device")
        offset = tensor.data_ptr() - self._handle.user_ptr
        nbytes = tensor.numel() * tensor.element_size()
        if offset < 0 or offset % tensor.element_size() or offset + nbytes > self._handle.size:
            raise ValueError("bound tensor range is outside its registered window")
        return WindowTensor(self, tensor, offset)


def _validate_num_contexts(num_contexts):
    if type(num_contexts) is not int or num_contexts < 0:
        raise ValueError("num_contexts must be a non-negative integer")


class CommTransport:
    """NCCL symmetric-window transport owned by one or more Buffers on an EP group."""

    def __init__(self, group, *, num_sms, num_contexts=0, timing=None, allocator=None):
        _validate_num_contexts(num_contexts)
        version = nccl.get_version().libnccl
        if version.version.release != (2, 32, 3):
            raise RuntimeError(
                f"MoonEP requires NCCL 2.32.3, loaded {version.version} from {version.path}. "
                "Select the matching library before starting Python"
            )
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Create the Buffer before CUDA Graph capture")
        self.group = group
        self.rank = dist.get_rank(group)
        self.world_size = dist.get_world_size(group)
        self.device = torch.cuda.current_device()
        self._allocator = allocator
        self._timing = timing
        self.resource_timings = []
        self._windows = {}
        self._attached_buffers = weakref.WeakKeyDictionary()
        self._closed = False
        self.device_resource = None

        def timed(name):
            if self._timing is None:
                return lambda: None
            started = time.perf_counter()
            return lambda: self._timing(name, time.perf_counter() - started)

        done = timed("unique_id_broadcast")
        # Signal IDs and communicator requirements must agree on every rank.
        config = (num_sms, num_contexts)
        bootstrap = [None] * self.world_size
        unique_id = nccl.get_unique_id() if self.rank == 0 else None
        dist.all_gather_object(bootstrap, (unique_id, config), group=group)
        if any(peer_config != config for _, peer_config in bootstrap):
            raise ValueError("RDMA SM and GIN context counts must match across the EP group")
        done()
        done = timed("communicator_init")
        self.comm = nccl.Communicator.init(
            nranks=self.world_size, rank=self.rank, unique_id=bootstrap[0][0],
        )
        try:
            done()
            done = timed("communicator_setup")
            self.lsa_size = _lsa_domain_size(self.comm)
            self.num_domains = self.world_size // self.lsa_size
            self.domain, self.rail = divmod(self.rank, self.lsa_size)
            self.enabled = self.num_domains > 1
            if not self.comm.device_api_support:
                raise RuntimeError("NCCL device communication is unavailable")
            if self.enabled and self.comm.railed_gin_type == nccl.NcclGinType.NONE:
                raise RuntimeError("MoonEP RDMA requires same-rail NCCL GIN connectivity")
            # CUDA multicast mappings require at least two devices in the team.
            self.lsa_multimem_enabled = self.lsa_size > 1 and self.comm.multimem_support
            # Workload barriers use slot 0 and standalone rank readiness uses slot 3.
            requirements = nccl.NCCLDevCommRequirements(
                lsa_barrier_count=4,
                lsa_multimem=self.lsa_multimem_enabled,
            )
            self.num_channels = RDMA_CHANNELS_PER_SM * num_sms if self.enabled else 0
            self._combine_signal_base = self.num_channels * (self.num_domains - 1)
            self._prefetch_signal_base = 2 * self._combine_signal_base
            self._reduce_signal_base = self._prefetch_signal_base + self.num_domains
            requested_contexts = 0
            if self.enabled:
                if num_contexts == 0:
                    num_contexts = _default_gin_contexts()
                    # On CX-8, dispatch uses 17 contexts while weight prefetch after
                    # dispatch benefits from one per communication CTA up to 32.
                    requested_contexts = max(num_contexts, min(num_sms, 32))
                    detected = [None] * self.world_size
                    dist.all_gather_object(detected, (num_contexts, requested_contexts), group=group)
                    if any(peer != (num_contexts, requested_contexts) for peer in detected):
                        raise ValueError("RDMA SM and GIN context counts must match across the EP group")
                else:
                    requested_contexts = num_contexts
                requirements.gin_connection_type = nccl.NcclGinConnectionType.RAIL
                requirements.gin_context_count = requested_contexts
                requirements.gin_signal_count = self._reduce_signal_base + REDUCE_SIGNALS + self.num_domains
                requirements.gin_counter_count = self.num_channels
                requirements.gin_strong_signals_required = True
                requirements.rail_gin_barrier_count = 4
            done()
            done = timed("device_communicator_create")
            self._requirements = requirements
            self.device_resource = self.comm.create_dev_comm(requirements=requirements)
            self.allocated_contexts = _allocated_gin_contexts(self.device_resource)
            usable = _usable_gin_contexts(requirements.gin_context_count, self.allocated_contexts)
            self.num_contexts = min(num_contexts, usable) if self.enabled else 0
            self._prefetch_contexts = min(num_sms, usable)
            if self.enabled and not self.num_contexts:
                raise RuntimeError("NCCL allocated no GIN contexts for multi-domain RDMA")
            self.comm_arg = ctypes.c_void_p(self.device_resource.ptr)
            done()
        except BaseException:
            if self.device_resource is not None:
                self.device_resource.close()
            self.comm.destroy()
            raise

    @property
    def closed(self) -> bool:
        return self._closed

    def _check_live(self):
        if self._closed:
            raise RuntimeError("MoonEP comm transport has been destroyed")
        if torch.cuda.current_device() != self.device:
            raise RuntimeError("MoonEP comm transport used on a different CUDA device")

    def _attach_buffer(self, buffer):
        """Bind this Buffer to independent LSA epochs and GIN signals."""
        self._check_live()
        # Sequential users (including benchmark shape changes) reuse the primary
        # DevComm. Concurrent Buffers have independent barrier and signal state.
        # Buffer separately orders the cooperative launches on their streams.
        if self.device_resource not in self._attached_buffers.values():
            self._attached_buffers[buffer] = self.device_resource
            return self.comm_arg
        with _collective_setup(self.group, "Create Buffer device communicator"):
            resource = self.comm.create_dev_comm(requirements=self._requirements)
            # Register before checking so Buffer.destroy also closes it on failure.
            self._attached_buffers[buffer] = resource
            if self.enabled and _allocated_gin_contexts(resource) != self.allocated_contexts:
                raise RuntimeError("NCCL GIN context count changed on the shared transport")
        return ctypes.c_void_p(resource.ptr)

    def _detach_buffer(self, buffer):
        """Release a private DevComm after the Buffer has collectively drained."""
        resource = self._attached_buffers.pop(buffer, None)
        if resource is not None and resource is not self.device_resource and not self._closed:
            resource.close()

    def register(self, backing: torch.Tensor) -> CommWindow:
        self._check_live()
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Register comm window storage before CUDA Graph capture")
        granularity = get_vmm_granularity()
        if (
            not backing.is_cuda
            or backing.device.index != self.device
            or not backing.is_contiguous()
            or backing.nbytes == 0
            or backing.data_ptr() % granularity
            or backing.nbytes % granularity
        ):
            raise ValueError("window backing must be a contiguous, recommended-granularity aligned CUDA allocation")
        return self._register_validated(backing)

    def _register_validated(self, backing: torch.Tensor) -> CommWindow:
        byte_offset = backing.storage_offset() * backing.element_size()
        key = (backing.untyped_storage()._cdata, byte_offset, backing.nbytes)
        if key not in self._windows:
            started = time.perf_counter() if self._timing is not None else None
            handle = self.comm.register_window(backing, flags=nccl.WindowFlag.COLL_SYMMETRIC)
            if started is not None:
                self.resource_timings.append(dict(operation='register_window', bytes=backing.nbytes,
                                                  seconds=time.perf_counter() - started))
            if not handle.is_valid:
                raise RuntimeError("NCCL did not create a symmetric window")
            try:
                self._windows[key] = CommWindow(backing, handle, self)
            except BaseException:
                handle.close()
                raise
        return self._windows[key]

    def validate_expert_pair(self, tensor, pool, epn):
        """Return the local CUDA tensor paired with a registered replica pool."""
        if not isinstance(tensor, torch.Tensor) or not isinstance(pool, WindowTensor):
            raise TypeError("provide a local CUDA tensor and a registered replica pool")
        if not tensor.is_cuda or tensor.device.index != self.device or pool.tensor.device != tensor.device:
            raise ValueError("local gradient or weight and pool must be on the transport device")
        window = pool.window
        if window._owner is not self or not window.is_valid:
            raise ValueError("window bindings must be live windows on this communicator")
        if (pool.offset < 0 or pool.offset + pool.nbytes > window._handle.size
                or pool.tensor.data_ptr() != window._handle.user_ptr + pool.offset):
            raise ValueError("window binding disagrees with its registered window")
        if (tensor.ndim < 2 or not tensor.nbytes or pool.tensor.shape[:1] != (epn,)
                or not tensor.is_contiguous() or not pool.tensor.is_contiguous()):
            raise ValueError("invalid contiguous expert payload or replica pool capacity")
        if tensor.shape[1:] != pool.tensor.shape[1:] or tensor.dtype != pool.tensor.dtype:
            raise ValueError("local and pool per-expert shapes and dtypes must match")
        return tensor

    def allocate(self, shape, dtype: torch.dtype) -> WindowTensor:
        self._check_live()
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Allocate comm windows before CUDA Graph capture")
        backing = tensor = None
        try:
            # register_window is collective on a separate communicator. All ranks must
            # finish local setup before any rank can enter it or start tearing down.
            with _collective_setup(self.group, "Allocate comm window"):
                nbytes = math.prod(shape) * dtype.itemsize
                if nbytes <= 0:
                    raise ValueError("window allocations must be nonempty")
                gran = get_vmm_granularity()
                started = time.perf_counter() if self._timing is not None else None
                if self._allocator is None:
                    padded = (nbytes + gran - 1) // gran * gran
                    backing = nccl.torch.empty(padded, dtype=torch.uint8, device=self.device)
                    if backing.data_ptr() % gran or backing.nbytes % gran:
                        raise ValueError("unaligned NCCL window allocation")
                else:
                    backing = allocate_window(self._allocator, nbytes, self.device, granularity=gran)
                if started is not None:
                    self.resource_timings.append(dict(operation='allocate', bytes=backing.nbytes,
                                                      seconds=time.perf_counter() - started))
                tensor = backing[:nbytes].view(dtype).view(shape)
            return self._register_validated(backing).bind(tensor)
        finally:
            del tensor, backing

    def synchronize(self):
        self._check_live()
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("comm resource retirement is not allowed during CUDA Graph capture")
        torch.cuda.synchronize(self.device)
        dist.barrier(group=self.group)
        torch.cuda.synchronize(self.device)

    def unregister(self, windows):
        self._check_live()
        windows = set(windows)
        if any(window._owner is not self for window in windows):
            raise ValueError("comm windows must belong to this communicator")
        self.synchronize()
        for key, window in list(self._windows.items())[::-1]:
            if window in windows:
                window._handle.close()
                del self._windows[key]

    def destroy(self):
        if self._closed:
            return
        started = time.perf_counter()
        self.synchronize()
        if self._timing:
            self._timing("destroy_drain", time.perf_counter() - started)
        started = time.perf_counter()
        for key, window in reversed(list(self._windows.items())):
            window._handle.close()
            del self._windows[key]
        if self._timing:
            self._timing("window_close", time.perf_counter() - started)
        started = time.perf_counter()
        self.device_resource.close()
        if self._timing:
            self._timing("device_communicator_close", time.perf_counter() - started)
        started = time.perf_counter()
        self.comm.destroy()
        self._attached_buffers.clear()
        if self._timing:
            self._timing("communicator_destroy", time.perf_counter() - started)
        self._closed = True
