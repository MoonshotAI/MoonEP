# DeepSeek V4 training examples

The V4-Flash text examples use the upstream [FSDPTurbo][turbo] model and training loop.

## Installation

On each node, use a Linux environment with a CANN toolkit and matching
PyTorch and TorchNPU packages for the target device. The example was
developed with Python 3.12. Replace the local path placeholders below.

~~~bash
export MOONEP_ROOT="/path/to/MoonEP"
export FSDP_TURBO_ROOT="/path/to/FSDPTurbo"
export VENV_ROOT="/path/to/venv"
export CANN_SET_ENV="/path/to/cann/set_env.sh"

source "$CANN_SET_ENV"
source "$VENV_ROOT/bin/activate"
python -m pip config --site set global.index-url \
  https://repo.huaweicloud.com/repository/pypi/simple/
python -m pip install "setuptools>=64" wheel
~~~

Install the pinned FSDPTurbo revision and its text-training dependencies.
The editable install uses `--no-deps` to preserve the framework versions
provided by the training environment.

~~~bash
git clone https://gitcode.com/Ascend/FSDPTurbo.git "$FSDP_TURBO_ROOT"
git -C "$FSDP_TURBO_ROOT" checkout 92373def6e35e4646a441d20a2746dde515758e2
python -m pip install --no-deps -e "$FSDP_TURBO_ROOT"
python -m pip install \
  "pyyaml>=6.0" "transformers>=5.16.0,<=5.22.2" \
  "safetensors>=0.4.0" "datasets>=2.14.0" "pillow>=9.0.0" tiktoken
~~~

For the MoonEP backend, use a checkout that contains `npu_patch/` and this
example. From that checkout, run the build for your device using the same
Python environment as training. The script initializes submodules, builds
CANN SHMEM and the device kernels, and installs `npu_patch`.

~~~bash
cd "$MOONEP_ROOT"
~~~

On Ascend A3 (Ascend910_93), run:

~~~bash
bash npu_patch/scripts/build_a3.sh
~~~

On Ascend 950 (A5), run:

~~~bash
bash npu_patch/scripts/build_a5.sh
~~~

Check the NPU environment and the MoonEP extension before launching:

~~~bash
python - <<'PY'
import torch
import torch_npu
import transformers
import fsdp_turbo
import npu_patch._C

print("torch:", torch.__version__)
print("torch-npu:", torch_npu.__version__)
print("transformers:", transformers.__version__)
assert torch.npu.is_available(), "No NPU visible to PyTorch"
print("Visible NPUs:", torch.npu.device_count())
PY
~~~

## YAML recipes for eight nodes

Both recipes train the first 4 layers of DeepSeek-V4-Flash with one routed
expert per rank in each layer. The A3 recipe (`a3_8x16.yaml`) sets
FSDP=EP=128 and keeps 128 routed experts per layer. The Ascend 950 recipe
(`a5_8x8.yaml`) sets FSDP=EP=64 and keeps 64. For hash-routed layers,
checkpoint entries that point to pruned experts are remapped to retained experts.

Both backends use the model's router by default (`parallel.fixed_router: false`).
Set `parallel.fixed_router: true` in either recipe to use FSDPTurbo's
deterministic round-robin expert assignments with equal routing weights for debugging.

Export `NNODES`, `NPROC_PER_NODE`, `MASTER_ADDR`, and `MASTER_PORT` on
every node. Use the reachable address of node 0 as `MASTER_ADDR`, and set
`NODE_RANK` to the node's rank. Set `FSDP_TURBO_ROOT` to the upstream checkout.
FSDP and EP span the full job, and the routed expert count must be divisible
by EP.

### Model, weights, and data

Set these variables on every node before launching. The paths below are
placeholders. Relative paths resolve from the launcher's working directory.

```bash
export DSV4_MODEL_PATH="/path/to/DeepSeek-V4-Flash-BF16"
export DSV4_DATA_PATH="/path/to/train.jsonl"
# Set this only when the weights are stored separately.
# export DSV4_WEIGHTS_PATH="/path/to/bf16-weights"
```

The model directory contains `config.json` and the tokenizer files. The
weights directory contains `model.safetensors.index.json` and the BF16
safetensors shards referenced by the index. When `DSV4_WEIGHTS_PATH` is unset
or empty, the launcher reads the weights from `DSV4_MODEL_PATH`. Each rank
reads its own weight slices after EP/FSDP sharding.

`DSV4_DATA_PATH` points to a JSONL or Parquet file. The default text column
is `text`. Change `data.text_column` in the recipe to use another column.
A JSONL sample looks like this:

```jsonl
{"text": "A training sample."}
```

Each node needs equivalent training files. The dataset needs at least
`NNODES * NPROC_PER_NODE * micro_batch_size` samples after preprocessing.
Each optimizer step processes one microbatch per rank.
The A3 recipe sets `data.max_seq_length: 1024` and the Ascend 950 recipe
sets `data.max_seq_length: 4096`. Both set `data.repeat: true` and
`training.steps: 2000`.
With repetition enabled, training starts another pass over the dataset as
needed to reach `training.steps`. Set `data.repeat: false` to limit training
to one pass, up to the same step limit. Both modes use complete batches.

### Launch

Expose the device count in the recipe on each node and launch from the
MoonEP checkout.

```bash
# Run on each node after exporting the environment variables above.
NNODES=8 NPROC_PER_NODE=16 python npu_patch/example/deepseek_v4/run.py npu_patch/example/deepseek_v4/a3_8x16.yaml
# Use this command for the 950 cluster.
NNODES=8 NPROC_PER_NODE=8 python npu_patch/example/deepseek_v4/run.py npu_patch/example/deepseek_v4/a5_8x8.yaml
```

On hosts with CANN and ATB under `/usr/local/Ascend`, the shell launcher
loads both environments and defaults to the eight-node 950 recipe:

```bash
bash npu_patch/example/deepseek_v4/run.sh
```

Use the same backend across all eight nodes. Add
`--backend all2all` for the HCCL baseline or `--dry-run` to inspect the
recipe and torchrun arguments with addresses and file paths omitted.

SHMEM bootstrap defaults to `MASTER_ADDR` at `MASTER_PORT + 1`.
Use `MOONEP_SHMEM_IP_PORT` to override the endpoint.
The Ascend 950 recipe enables UDMA for dispatch, combine, and weight prefetch
under `parallel.moonep_config`. Gradient reduction uses MTE.
The current A3 MoonEP kernels use MTE, which requires peer-accessible
device memory across the full EP group, such as an HCCS domain spanning
the nodes. The TCP endpoint only initializes the group. On nodes connected
solely by RoCE/RDMA, use the HCCL All-to-All backend.

```text
npu_patch/example/deepseek_v4/
├── README.md
├── a3_8x16.yaml            -> 128-rank recipe
├── a5_8x8.yaml             -> 64-rank recipe
├── run.py                 -> YAML validation and torchrun
├── run.sh                 -> shell launcher
├── train.py               -> FSDPTurbo training loop and step timing
└── flash_model.py          -> configurable model and shard-local weight loading
```

Both recipes default to MoonEP and derive its token capacity from the
microbatch and sequence length in YAML. Use FSDPTurbo revision `92373def6e35`.

[turbo]: https://gitcode.com/Ascend/FSDPTurbo
