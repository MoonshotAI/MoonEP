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

"""Run DeepSeek-V4-Flash with the FSDPTurbo training loop."""

import argparse
import os
import time
from dataclasses import replace
from pathlib import Path

import torch
import torch.distributed as dist
from fsdp_turbo.fsdp_turbo import FSDPTurbo
from fsdp_turbo.fsdp_turbo_config import MoonEPConfig, load_config_from_yaml
from fsdp_turbo.training.dataloader import _load_text_dataset, _process_text_dataset
from fsdp_turbo.training.trainer import BaseTrainer
from torch.distributed.fsdp import FSDPModule
from torch.utils.data import DataLoader, DistributedSampler
from transformers import PreTrainedTokenizerFast

from flash_model import build_model, load_sharded_weights


class FlashTrainer(BaseTrainer):
    def __init__(self, config):
        super().__init__(config)
        self.model_path = Path(os.environ["DSV4_MODEL_PATH"])
        self.weights_path = Path(os.environ.get("DSV4_WEIGHTS_PATH") or self.model_path)
        self.step_started = None

    def build_tokenizer(self):
        return PreTrainedTokenizerFast.from_pretrained(self.model_path)

    def build_model(self):
        model = FSDPTurbo(self.config, build_model(self.model_path, self.config))
        try:
            load_sharded_weights(model.model, self.weights_path)
        except Exception:
            model.close()
            raise
        model.register_forward_pre_hook(self._time_forward, prepend=True)
        return model

    def _release_model_resources(self):
        torch.accelerator.synchronize()
        if dist.is_initialized():
            dist.barrier()
        super()._release_model_resources()

    def build_optimizer(self):
        groups = {"ep": [], "non_ep": []}
        for name, parameter in self.model.named_parameters():
            if parameter.requires_grad:
                group = "ep" if ".mlp.experts." in name else "non_ep"
                groups[group].append(parameter)
        for module in self.model.modules():
            if isinstance(module, FSDPModule):
                module.set_reshard_after_forward(True, recurse=False)

        config = self.config.optimizer
        return torch.optim.AdamW(
            [{"params": params} for params in groups.values() if params],
            lr=config.lr, betas=(config.adam_beta1, config.adam_beta2),
            eps=config.adam_epsilon, weight_decay=config.weight_decay, fused=True,
        )

    def build_dataloader(self):
        data = replace(self.config.data, dataset_path=os.environ["DSV4_DATA_PATH"])
        dataset = _process_text_dataset(_load_text_dataset(data), data, self.tokenizer)
        sampler = DistributedSampler(dataset, shuffle=False, drop_last=True)
        if len(sampler) < data.batch_size:
            raise ValueError(f"Expected at least {dist.get_world_size() * data.batch_size} training samples")
        return DataLoader(dataset, batch_size=data.batch_size, sampler=sampler, drop_last=True)

    def _time_forward(self, module, inputs):
        if self.step_started is None:
            torch.accelerator.synchronize()
            dist.barrier()
            torch.accelerator.synchronize()
            self.step_started = time.perf_counter()

    def _on_optimizer_step(self):
        lr = self.optimizer.param_groups[0]["lr"]
        grad_norm = super()._on_optimizer_step()
        if self.step_started is not None:
            torch.accelerator.synchronize()
            dist.barrier()
            torch.accelerator.synchronize()
            elapsed = (time.perf_counter() - self.step_started) * 1000
            self.step_started = None
            if dist.get_rank() == 0:
                print(f"ALIGNED_STEP {self._global_step + 1} {elapsed:.4f} {lr:.12e}", flush=True)
        return grad_norm


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    args = parser.parse_args()

    config = load_config_from_yaml(args.config)
    config.checkpoint.output_dir = str(args.config.parent / config.checkpoint.output_dir)
    ep_plan = config.distributed.ep_plan
    if ep_plan.dispatcher == "moonep" and (endpoint := os.environ.get("MOONEP_SHMEM_IP_PORT")):
        if ep_plan.moonep_config is None:
            ep_plan.moonep_config = MoonEPConfig()
        ep_plan.moonep_config.shmem_ip_port = endpoint
    torch.npu.aclnn.allow_hf32 = False
    trainer = FlashTrainer(config)
    try:
        trainer.setup()
        trainer.train()
    finally:
        if trainer.model is not None:
            trainer.model.close()
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
