#!/usr/bin/env bash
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

# One-command Ascend 950 (A5) build + install for MoonEP.
#
# Thin wrapper: the build itself is implemented once in build_base.sh, which
# selects bisheng arch=a5 for -soc_type Ascend950. See that script for the full
# step list and the shared switches (BUILD_DIR, FORCE_SHMEM, SHMEM_HOME_PATH,
# ASCEND_MOONEP_RUNTIME_INCLUDE_DIR).
#
# Usage:
#   bash npu_patch/scripts/build_a5.sh [CANN_SET_ENV]
#   FORCE_SHMEM=1 bash npu_patch/scripts/build_a5.sh [CANN_SET_ENV]
#
# A5 notes:
#   - Only product with SIMT: the udma/urma kernels (test_npu/urma/*) are
#     runnable only here; every other SoC must not run --use_urma.
#   - Default build dir: build_ascend_a5.
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
exec bash "${SCRIPT_DIR}/build_base.sh" -soc_type Ascend950 "$@"