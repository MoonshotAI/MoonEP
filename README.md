# MoonEP

MoonEP is a communication library for expert parallelism in mixture-of-experts
(MoE) models. It replicates busy experts across GPUs to balance the work.
By default, each rank processes exactly `S × K` rows before padding, where
`S` is the input token count per rank and `K` is the number of experts per token.

[Get started](#build-and-test) · [API Usage](#api-usage) · [Benchmarks](#performance)

## Updates

- **[2026/12]** We open-sourced MoonEP for PPU devices. See [MoonEP-PPU](https://github.com/MoonshotAI/MoonEP-PPU) for details.
- **[2026/12]** Added multi-domain RDMA, [dynamic per-rank token quotas](#per-rank-token_quotas),
  MXFP8 dispatch, and support for expert counts not divisible by EP size.
  Introduced `ExpertPool` for simpler integration, a lower default communication
  budget of 16 SMs, and other improvements.

## Performance

In an earlier eight-rank NVLink benchmark, MoonEP's normalized training step
time stayed nearly flat as the target Max VIO rose from 0.2 to 20.

<img src="figure/comm_vs_deepep.png" alt="Dispatch and combine times for MoonEP and DeepEP v2 as routing imbalance increases" width="800">

<img src="figure/e2e_vs_deepep.png" alt="Training step time for MoonEP and DeepEP as routing imbalance increases" width="800">

See the [benchmark guide](benchmarks/README.md) to run your own measurements.

## Build and test

Start with Linux, CUDA-enabled PyTorch and the CUDA 13 toolkit. From the
repository root, install MoonEP and run a smoke test on two NVLink GPUs.

```bash
python -m pip install setuptools wheel ninja pytest
python -m pip install --use-pep517 --no-build-isolation -e .
torchrun --standalone --nproc-per-node=2 -m pytest -q \
  'tests/test_e2e.py::test_uneven_experts[one-per-rank]'
```

Use NCCL 2.32.3 with the host library and device bitcode from the same
installation. Across NVLink domains, MoonEP also requires NCCL GIN connectivity.

<details>
<summary>If your system loads a different NCCL version</summary>

Select the NCCL wheel installed by MoonEP before starting Python.

```bash
export NCCL_HOME="$(python -c 'from importlib.metadata import distribution; print(distribution("nvidia-nccl-cu13").locate_file("nvidia/nccl"))')"
export LD_LIBRARY_PATH="$NCCL_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

</details>

## API Usage

A minimal forward pass with two ranks, one expert per rank, and top-1 routing.

```python
from moonep import Buffer, ExpertPool, ExpertSpec

# Initialize once
buf = Buffer(
    S=S, H=H, K=1, E=2, num_ep_ranks=2,
    weight=ExpertSpec.from_tensors(gate, up, down), grad=None,
)
gate_pool, up_pool, down_pool = [
    ExpertPool(w.shape, w.dtype) for w in (gate, up, down)
]

# Dispatch tokens
rows, _, cu_seqlens, plan = buf.dispatch(
    x, topk_experts_sk=topk_ids, tokens_per_expert=counts,
)

# Prefetch replicated expert weights
buf.prefetch_weight(
    plan,
    local_gate_weight=gate, gate_prefetch_buffer=gate_pool,
    local_up_weight=up, up_prefetch_buffer=up_pool,
    local_down_weight=down, down_prefetch_buffer=down_pool,
)

# Run your expert computation
out = run_experts(
    rows, cu_seqlens,
    local_weights=(gate, up, down),
    replica_weights=(gate_pool.local, up_pool.local, down_pool.local),
)

# Combine outputs
y, _, _ = buf.combine(plan, out)

# Clean up at shutdown
buf.destroy()
```

`cu_seqlens` gives the cumulative token counts after padding, with local
experts first and replicas next. `run_experts` is supplied by the caller.

For training, see the [end-to-end tests](tests/test_e2e.py) and
[Buffer API](moonep/api.py).

## Per-rank `token_quotas`

By default, MoonEP distributes computation evenly across ranks. With per-rank
token quotas, you can assign less work to slower GPUs or allow some imbalance
to reduce expert replication and communication overhead.

Quotas can be updated at every step without reallocating buffers or
recapturing CUDA Graphs.

Set `max_token_quota` to the largest quota you expect. Every rank must pass
the same values in a contiguous CUDA `int32` tensor. For `R` ranks, check
`0 <= q[r] <= max_token_quota`, `sum(q) >= R * S * K` and
`(R - 1) * max(q) <= sum(q)`.

An override applies to one dispatch. Omit `plan` when passing new quotas.
For CUDA Graphs, update `q` in place on the replay stream before replay.

## Sharing an activation window across batch sizes

For eager BF16 inference in a single NVLink domain, build the same pool on
every rank. Each entry is a Buffer with its own `S`, planner, routing metadata
and scratch space. The largest entry owns the hidden communication window.
The other entries reuse its prefix with their own padded row counts.

```python
pool = Buffer.create_capacity_pool(
    capacities=(128, 256, 384), H=4096, K=2, E=8, num_ep_ranks=2,
    weight=ExpertSpec.from_gate_shape("bf16", (2048, 4096)),
)
try:
    # All ranks agree on S before each step. Inputs must have S rows.
    for size in (128, 384, 256, 128):
        buf = pool[size]
        # Run dispatch, optional prefetch, expert computation and combine
        # on this buffer before selecting another tier.
finally:
    for size in sorted(pool):
        pool[size].destroy()  # Owner last, before process group teardown.
```

Use synchronous copy-out on the creating CUDA stream. Keep one step in
flight, select tiers in the same order on all ranks, and keep each plan
with its originating tier. The pool does not support gradients, custom
token quotas, CUDA Graph capture, asynchronous calls or zero-copy outputs.

Creation allocates all tiers up front. This can use more memory than a
single small Buffer. Only the hidden window is shared. To compare with
independent buffers, include each tier's private storage and window
alignment in the measurement. See [the two-rank test](tests/test_capacity_pool.py)
for a complete dispatch/combine example.

## Acknowledgments

MoonEP draws on [DeepEP](https://github.com/deepseek-ai/DeepEP),
[Echo](https://arxiv.org/abs/2603.07685), [UltraEP](https://github.com/Dots-Infra/UltraEP)
and AcclEP (Alibaba’s EP communication library).

## Citation

```bibtex
@misc{moonep2026,
  title={MoonEP: A Perfectly Balanced Expert Parallelism Library via Dynamic Redundant Experts},
  author={Yutian Chen, Cong Li, Yucheng Wang, Ming Wei},
  year={2026},
  publisher={GitHub},
  howpublished={\url{https://github.com/MoonshotAI/MoonEP}},
}
```
