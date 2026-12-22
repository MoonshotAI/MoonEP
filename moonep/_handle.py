"""Completion and storage lifetime for one asynchronous Buffer operation."""

import torch


class MoonEPHandle:
    """Keep launch arguments alive until the originating stream can reuse them.

    `wait()` enqueues a dependency on the current stream. Pass another stream
    with `wait(stream=...)`. Waiting on the originating stream releases the arguments,
    as does observing GPU completion with `query()` or `synchronize()`.
    The completion event remains available for subsequent waits on any stream.
    A `with handle:` block waits on exit so its body can overlap communication.
    """

    def __init__(self, event: torch.cuda.Event, origin: torch.cuda.Stream, pinned: tuple) -> None:
        self._event = event
        self._origin = origin
        self._pinned: tuple | None = pinned

    def wait(self, *, stream: torch.cuda.Stream | None = None) -> None:
        if stream is None:
            stream = torch.cuda.current_stream()
        self._event.wait(stream)
        if stream == self._origin:
            self._pinned = None

    def synchronize(self) -> None:
        self._event.synchronize()
        self._pinned = None

    def query(self) -> bool:
        if not self._event.query():
            return False
        self._pinned = None
        return True

    def __enter__(self) -> "MoonEPHandle":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.wait()

    def __del__(self):
        if getattr(self, "_pinned", None) is not None:
            try:
                self.wait(stream=self._origin)
            except RuntimeError:
                self.synchronize()
