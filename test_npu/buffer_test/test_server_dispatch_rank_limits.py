# Copyright 2026 Huawei Technologies Co., Ltd.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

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
