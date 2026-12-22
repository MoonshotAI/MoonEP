"""Device ordering for cooperative collectives issued by different Buffers."""

import threading
import weakref

import torch
from cuda.bindings import driver as cuda


class LaunchOrder:
    """Serialize an EP group's launches without pinning handles or their payloads.

    A cooperative grid can occupy every SM while waiting at its peer barrier.
    Opposite stream scheduling decisions on two GPUs can then prevent both
    matching grids from starting, even with fully independent communicators.
    """

    _groups = weakref.WeakValueDictionary()

    @classmethod
    def attach(cls, buffer, group, device):
        # A lone Buffer has no extra event traffic. Drain its untracked work
        # on arbitrary caller streams once when a second Buffer joins.
        order = cls._groups.setdefault((group, device), cls())
        if len(order._buffers) == 1:
            torch.cuda.synchronize(device)
        order._buffers.add(buffer)
        return order

    def __init__(self):
        self._buffers = weakref.WeakSet()
        self.lock = threading.Lock()
        self._eager = None
        self._capture = None

    @property
    def shared(self):
        return len(self._buffers) > 1

    def detach(self, buffer):
        self._buffers.discard(buffer)
        if not self.shared:
            # Buffer.destroy() has already drained the device.
            self._eager = self._capture = None

    def wait(self, stream):
        """Called under lock, after the execution stream has joined any capture."""
        # Recording a CUDA graph builds dependencies inside that graph only.
        # Two captures can reuse the very same streams, so compare capture IDs.
        capture_id = None
        previous = self._eager
        if torch.cuda.is_current_stream_capturing():
            result, status, ident, *_ = cuda.cuStreamGetCaptureInfo(cuda.CUstream(stream.cuda_stream))
            if (result != cuda.CUresult.CUDA_SUCCESS
                    or status != cuda.CUstreamCaptureStatus.CU_STREAM_CAPTURE_STATUS_ACTIVE):
                raise RuntimeError(f"Cannot identify CUDA graph capture ({result}, {status})")
            capture_id = int(ident)
            previous = self._capture

        if previous is not None:
            prev_id, prev_stream, done = previous
            if prev_id == capture_id and prev_stream != stream:
                stream.wait_event(done)
        return capture_id

    def record(self, capture_id, stream, done):
        # Keep only the event for this launch. A later wait_stream would
        # also wait for unrelated work queued on the caller's stream.
        if capture_id is None:
            self._eager = (None, stream, done)
        else:
            self._capture = (capture_id, stream, done)
