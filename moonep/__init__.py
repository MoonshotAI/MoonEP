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

from . import _backend as _backend

if _backend.npu_enabled():
    # NPU backend: expose the vendored Ascend implementation directly. The
    # CUDA/cutlass GPU kernel stack (moonep.api, moonep.planning,
    # dispatch/combine/prefetch/...) is deliberately NOT imported here: those
    # modules import `cuda.bindings.driver` / `cutlass`, which are not installed
    # on an NPU-only host and are never used by the NPU backend.
    # `moonep.buffer` re-exports its NPU-only helpers itself.
    from npu_patch.api import Buffer as Buffer
    from npu_patch.planning import MoonEPCommPlan as MoonEPCommPlan
    from npu_patch.shmem_runtime import ShmemRuntime as ShmemRuntime
else:
    from .api import Buffer, MoonEPCommPlan as MoonEPCommPlan


def init_shmem(group=None, **kwargs):
    """Initialize the shmem symmetric heap on NPU (no-op on GPU).

    Required on Ascend before the first dispatch/combine/prefetch/reduce_grad,
    after every ``Buffer`` has been constructed. On GPU this is a no-op so
    single-file test/benchmark code can call it unconditionally.
    """
    if not _backend.npu_enabled():
        return
    from npu_patch.shmem_runtime import ShmemRuntime
    ShmemRuntime.init_with_buffer(group=group, **kwargs)


__all__ = [
    "Buffer",
    "MoonEPCommPlan",
    "init_shmem",
]
