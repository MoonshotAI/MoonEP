# SPDX-License-Identifier: Apache-2.0
"""Host-side server dispatch rank limits (no NPU allocation or process group)."""

from types import SimpleNamespace

import pytest

from npu_patch import Buffer
from npu_patch._common import validate_server_dispatch_ranks


@pytest.mark.parametrize("ranks", [8, 16, 496, 512])
def test_server_dispatch_accepts_supported_rank_count(ranks):
    validate_server_dispatch_ranks(ranks)


@pytest.mark.parametrize("ranks", [0, 4, 24, 520, 528, 1024])
def test_server_dispatch_rejects_unsupported_rank_count_before_planning(ranks):
    # No SHMEM views or kernel objects: invalid topology must be rejected
    # before dispatch touches either one, even for hidden-only calls.
    buffer = SimpleNamespace(_require_ctx=lambda: {
        "R": ranks, "dedup_mode": "server", "_dispatch_use_udma": True,
    })
    with pytest.raises(ValueError, match=rf"up to 512; got R={ranks}$"):
        Buffer.dispatch(buffer, None)
