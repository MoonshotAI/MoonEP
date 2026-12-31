#!/bin/bash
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

# Usage: bash run.sh [recipe.yaml] [--backend moonep|all2all] [--dry-run]
# Set MASTER_ADDR, NODE_RANK, FSDP_TURBO_ROOT, DSV4_MODEL_PATH, and DSV4_DATA_PATH.
set -eo pipefail
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
MOONEP_ROOT=${MOONEP_ROOT:-$(cd "${SCRIPT_DIR}/../../.." && pwd)}
export FSDP_TURBO_ROOT=${FSDP_TURBO_ROOT:-/path/to/FSDPTurbo}
export DSV4_MODEL_PATH=${DSV4_MODEL_PATH:-/path/to/DeepSeek-V4-Flash-0731-BF16}
export DSV4_DATA_PATH=${DSV4_DATA_PATH:-/path/to/data.jsonl}
export NNODES=${NNODES:-8}
export NODE_RANK=${NODE_RANK:-0}
export NPROC_PER_NODE=${NPROC_PER_NODE:-8}
export MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
export MASTER_PORT=${MASTER_PORT:-29536}
export HCCL_HOST_SOCKET_PORT_RANGE="auto"
export HCCL_NPU_SOCKET_PORT_RANGE="auto"
export HCCL_SOCKET_IFNAME=enp
export GLOO_SOCKET_IFNAME=enp
export HCCL_DFS_CONFIG="inconsistent_check:off"
export HCCL_CONNECT_TIMEOUT=3600
export HCCL_EXEC_TIMEOUT=3600
# export HCCL_OP_EXPANSION_MODE=AIV
export MOONEP_SHMEM_IP_PORT=${MOONEP_SHMEM_IP_PORT:-tcp://${MASTER_ADDR}:$((MASTER_PORT + 1))}
DRY_RUN=""
RECIPE=""
EXTRA=()
while [ $# -gt 0 ]; do
    case "$1" in
        --dry-run) DRY_RUN="--dry-run"; shift ;;
        --backend) EXTRA+=(--backend "$2"); shift 2 ;;
        -*)        EXTRA+=("$1"); shift ;;
        *)         if [ -z "$RECIPE" ]; then RECIPE="$1"; else EXTRA+=("$1"); fi; shift ;;
    esac
done
[ -n "$RECIPE" ] || RECIPE="$SCRIPT_DIR/a5_8x8.yaml"
case "$RECIPE" in
    /*) ;;
    *)  if [ -f "${PWD}/${RECIPE}" ]; then RECIPE="${PWD}/${RECIPE}"
        elif [ -f "${SCRIPT_DIR}/${RECIPE}" ]; then RECIPE="${SCRIPT_DIR}/${RECIPE}"
        fi ;;
esac
unset PYTHONPATH
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
cd "$MOONEP_ROOT"
echo "[run] node_rank=${NODE_RANK}/${NNODES}  nproc=${NPROC_PER_NODE}  master=${MASTER_ADDR}:${MASTER_PORT}"
echo "[run] shmem=${MOONEP_SHMEM_IP_PORT}  model=${DSV4_MODEL_PATH}  data=${DSV4_DATA_PATH}"
echo "[run] recipe=${RECIPE}  dry_run=${DRY_RUN:-no}"
echo "[run] moonep=$(git rev-parse --short HEAD 2>/dev/null)  fsdpturbo=$(git -C "$FSDP_TURBO_ROOT" rev-parse --short HEAD 2>/dev/null)"
exec python "${SCRIPT_DIR}/run.py" "$RECIPE" \
    --node-rank "$NODE_RANK" ${DRY_RUN} "${EXTRA[@]}"
