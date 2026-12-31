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

"""Launch DeepSeek-V4-Flash with FSDPTurbo from a YAML recipe."""

import argparse
import ipaddress
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

import yaml

HERE = Path(__file__).resolve().parent
EXPERTS = "model.layers.{*}.mlp.experts"
FSDP_MODULES = ["model.embed_tokens", "model.layers.{*}", "model.norm"]
MODEL_OPS = dict.fromkeys(
    ("clipped_swiglu", "rms_norm", "mhc_pre_sinkhorn", "mhc_post", "sparse_flash_mla", "rope"), "eager"
) | {"sparse_flash_mla": "ascendc"}
UDMA_OPTIONS = {"dispatch_use_udma", "combine_use_udma", "prefetch_use_udma", "grad_reduce_use_udma"}
DEFAULTS = {
    "parallel": {"ep": None, "fsdp": None, "backend": "moonep", "fixed_router": False, "moonep_config": {}},
    "model": {"num_hidden_layers": 4, "n_routed_experts": 256},
    "data": {"text_column": "text", "max_seq_length": 1024, "micro_batch_size": 1, "repeat": True},
    "training": {"steps": 100, "seed": 42, "lr": 1e-5, "min_lr": 1e-6},
}


def required_env(env, name):
    value = env.get(name)
    if not value or not value.strip():
        raise ValueError(f"Set {name} in the environment")
    return value


def positive_int_env(env, name):
    try:
        value = int(required_env(env, name))
    except ValueError:
        raise ValueError(f"Set {name} to a positive integer") from None
    if value < 1:
        raise ValueError(f"Set {name} to a positive integer")
    return value


def shmem_endpoint(env, nnodes, master_addr, master_port):
    endpoint = env.get("MOONEP_SHMEM_IP_PORT")
    if not endpoint:
        if nnodes == 1:
            return None
        if master_port == 65535:
            raise ValueError("Set MOONEP_SHMEM_IP_PORT when MASTER_PORT is 65535")
        prefix = f"tcp6://[{master_addr}]" if ":" in master_addr else f"tcp://{master_addr}"
        endpoint = f"{prefix}:{master_port + 1}"
    try:
        address = urlsplit(endpoint)
        port = address.port
        if (
            address.scheme in ("tcp", "tcp6") and address.hostname and port
            and not (address.path or address.query or address.fragment or address.username)
            and port != master_port
        ):
            return endpoint
    except ValueError:
        pass
    raise ValueError("Set MOONEP_SHMEM_IP_PORT to a TCP endpoint on a separate port")


def read_recipe(path, world_size, backend=None):
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or raw.keys() - DEFAULTS.keys():
        raise ValueError("Expected recipe sections parallel, model, data and training")
    recipe = {}
    for name, defaults in DEFAULTS.items():
        section = raw.get(name, {})
        if not isinstance(section, dict):
            raise ValueError(f"{name} must be a mapping")
        if unknown := section.keys() - defaults.keys():
            raise ValueError(f"Unknown {name} keys: {', '.join(sorted(map(str, unknown)))}")
        recipe[name] = defaults | section

    parallel, model, data, training = (recipe[name] for name in DEFAULTS)
    if backend is not None:
        parallel["backend"] = backend
    for section, keys in (
        (model, ("num_hidden_layers", "n_routed_experts")),
        (data, ("max_seq_length", "micro_batch_size")),
        (training, ("steps",)),
    ):
        for key in keys:
            if type(section[key]) is not int or section[key] < 1:
                raise ValueError(f"{key} must be a positive integer")

    if world_size < 2:
        raise ValueError("This EP recipe requires at least two ranks")
    for axis in ("fsdp", "ep"):
        size = parallel[axis]
        if size is not None and (type(size) is not int or size != world_size):
            raise ValueError(f"parallel.{axis} must equal NNODES * NPROC_PER_NODE ({world_size})")
        parallel[axis] = world_size
    experts = model["n_routed_experts"]
    if not 6 <= experts <= 256 or experts % parallel["ep"]:
        raise ValueError("n_routed_experts must be in [6, 256] and divisible by EP")
    if model["num_hidden_layers"] > 43:
        raise ValueError("DeepSeek-V4-Flash has 43 available layers")
    if not 2 <= data["max_seq_length"] <= 4096:
        raise ValueError("max_seq_length must be in [2, 4096]")
    if type(training["seed"]) is not int or not 0 <= training["seed"] < 2**32:
        raise ValueError("seed must be an integer in [0, 2**32)")
    if not all(type(training[key]) in (int, float) for key in ("lr", "min_lr")) or not (
        0 < training["lr"] < float("inf") and 0 <= training["min_lr"] <= training["lr"]
    ):
        raise ValueError("Expected finite learning rates with 0 <= min_lr <= lr and lr > 0")
    if not isinstance(data["text_column"], str) or not data["text_column"].strip():
        raise ValueError("data.text_column must be a nonempty string")
    if not isinstance(data["repeat"], bool):
        raise ValueError("data.repeat must be true or false")
    if parallel["backend"] not in ("moonep", "all2all"):
        raise ValueError("parallel.backend must be moonep or all2all")
    if not isinstance(parallel["fixed_router"], bool):
        raise ValueError("parallel.fixed_router must be true or false")
    moonep_config = parallel["moonep_config"]
    if not isinstance(moonep_config, dict) or moonep_config.keys() - UDMA_OPTIONS:
        raise ValueError("parallel.moonep_config must be a mapping of supported UDMA options")
    if any(not isinstance(value, bool) for value in moonep_config.values()):
        raise ValueError("parallel.moonep_config UDMA options must be true or false")
    return recipe


def render_config(turbo_root, recipe):
    model, data, run, mesh = (recipe[key] for key in ("model", "data", "training", "parallel"))
    lr, min_lr, seed, steps = (run[key] for key in ("lr", "min_lr", "seed", "steps"))
    moonep = mesh["backend"] == "moonep"
    upstream = turbo_root / "examples/deepseekv4/config_train.yaml"
    config = yaml.safe_load(upstream.read_text(encoding="utf-8"))
    config["ops"] = dict.fromkeys(config["ops"], "eager") | MODEL_OPS
    config["model"].update(
        model_name_or_path="${DSV4_MODEL_PATH}", tokenizer_name_or_path="${DSV4_MODEL_PATH}",
        num_hidden_layers=model["num_hidden_layers"], n_routed_experts=model["n_routed_experts"],
        use_fused_lightning_indexer=False, indexer_loss_coeff=0.0, num_nextn_predict_layers=0,
    )
    config["data"].update(
        dataset_path="${DSV4_DATA_PATH}", text_column=data["text_column"],
        batch_size=data["micro_batch_size"], max_seq_length=data["max_seq_length"],
        num_workers=0, pin_memory=False, shuffle=False,
    )
    config["run"].update(max_steps=steps, num_train_epochs=steps if data["repeat"] else 1, seed=seed)
    config["checkpoint"].update(output_dir="unused-checkpoints", save_steps=steps + 1)
    config["optimizer"].update(lr=lr, min_lr=min_lr, warmup_ratio=0.0)
    config["memory"].update(recompute=False, swap_activation=False)
    parallel = config["distributed"]
    parallel.update(
        fully_shard_parallel_size=mesh["fsdp"], expert_parallel_size=mesh["ep"],
        expert_fully_shard_parallel_size=1, expert_data_parallel_size=1,
    )
    parallel["fsdp_plan"].update(
        apply_modules={name: {"reshard_after_forward": True} for name in FSDP_MODULES}, hook_modules=[],
        num_to_forward_prefetch=0, num_to_backward_prefetch=0, ignored_modules=[EXPERTS],
    )
    parallel["ep_plan"].update(
        dispatcher="moonep" if moonep else "custom_native_eager_forward",
        fixed_router=mesh["fixed_router"],
        apply_efsdp_modules=[] if moonep else [EXPERTS], enable_efsdp_prefetch=False,
        gradient_divide_factor=float(mesh["fsdp"]),
    )
    ep_plan = parallel["ep_plan"]
    settings = ep_plan.pop("moonep_config", None) or {}
    settings.pop("shmem_ip_port", None)
    if moonep and (settings := settings | mesh["moonep_config"]):
        ep_plan["moonep_config"] = settings
    return yaml.safe_dump(config, sort_keys=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("framework", nargs="?", choices=("turbo",), help=argparse.SUPPRESS)
    parser.add_argument("recipe", type=Path)
    parser.add_argument("--backend", choices=("all2all", "moonep"))
    parser.add_argument("--node-rank", type=int, default=os.getenv("NODE_RANK"))
    parser.add_argument("--dry-run", action="store_true", help="Validate and print native YAML without launching")
    args = parser.parse_args()
    try:
        env = os.environ.copy()
        nnodes = positive_int_env(env, "NNODES")
        nproc = positive_int_env(env, "NPROC_PER_NODE")
        master_addr = required_env(env, "MASTER_ADDR").strip()
        master_port = positive_int_env(env, "MASTER_PORT")
        if master_port > 65535:
            raise ValueError("MASTER_PORT must be <= 65535")
        if nnodes > 1:
            try:
                address = ipaddress.ip_address(master_addr)
            except ValueError:
                address = None
            if master_addr.lower() == "localhost" or (address and (address.is_loopback or address.is_unspecified)):
                raise ValueError("MASTER_ADDR must be reachable from every node")
        recipe = read_recipe(args.recipe, nnodes * nproc, backend=args.backend)
        if recipe["parallel"]["backend"] == "moonep":
            endpoint = shmem_endpoint(env, nnodes, master_addr, master_port)
            if endpoint is not None:
                env["MOONEP_SHMEM_IP_PORT"] = endpoint
        node_rank = args.node_rank
        if node_rank is None:
            if nnodes != 1 and not args.dry_run:
                raise ValueError("Set --node-rank or NODE_RANK on each node")
            node_rank = 0
        if not 0 <= node_rank < nnodes:
            raise ValueError(f"node rank must be in [0, {nnodes})")
        turbo_root = Path(required_env(env, "FSDP_TURBO_ROOT")).resolve()
        roots = [str(turbo_root), str(turbo_root / "examples/deepseekv4")]
        if env.get("PYTHONPATH"):
            roots.append(env["PYTHONPATH"])
        env.update(PYTHONPATH=os.pathsep.join(roots), PYTHONDONTWRITEBYTECODE="1")

        config_yaml = render_config(turbo_root, recipe)
        rank_args = [f"--nnodes={nnodes}", f"--nproc-per-node={nproc}", f"--node-rank={node_rank}"]
        if args.dry_run:
            print(config_yaml, end="")
            print("torchrun", *rank_args, '--master-addr="$MASTER_ADDR"', '--master-port="$MASTER_PORT"',
                  "train.py <config>")
            return 0
        env["DSV4_WEIGHTS_PATH"] = env.get("DSV4_WEIGHTS_PATH") or required_env(env, "DSV4_MODEL_PATH")
        for variable, filename in (
            ("DSV4_MODEL_PATH", "config.json"),
            ("DSV4_WEIGHTS_PATH", "model.safetensors.index.json"),
            ("DSV4_DATA_PATH", ""),
        ):
            asset = Path(required_env(env, variable)) / filename
            if not asset.exists():
                detail = f" containing {filename}" if filename else ""
                raise ValueError(f"{variable} must point to an available path{detail}")
        with TemporaryDirectory(prefix="moonep-dsv4-") as temp:
            config = Path(temp) / "turbo.yaml"
            config.write_text(config_yaml, encoding="utf-8")
            command = [
                sys.executable, "-m", "torch.distributed.run", *rank_args,
                f"--master-addr={master_addr}", f"--master-port={master_port}",
                str(HERE / "train.py"), str(config),
            ]
            return subprocess.run(command, env=env, check=False).returncode
    except (OSError, yaml.YAMLError):
        parser.error("Unable to read or process the recipe, trainer template, or launch files")
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    sys.exit(main())
