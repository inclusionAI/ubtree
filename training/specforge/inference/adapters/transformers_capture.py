# coding=utf-8
# Copyright 2026 The SpecForge team. All rights reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy at http://www.apache.org/licenses/LICENSE-2.0
"""Synchronous Qwen3 target prefill on the trainer device.

Capture only selected decoder outputs and the normalized final hidden state.
No target logits, KV cache, autograd graph, generation or external server is
needed. This object is not part of the draft module/FSDP/checkpoint hierarchy.
"""

from __future__ import annotations

import torch


class TransformersDFlashCapture:
    def __init__(self, target, layer_ids):
        if target.config.model_type != "qwen3" or not hasattr(target, "layers"):
            raise ValueError(
                "Transformers DFlash capture currently supports Qwen3Model only"
            )
        self.layer_ids = tuple(layer_ids)
        if (
            not self.layer_ids
            or len(set(self.layer_ids)) != len(self.layer_ids)
            or any(
                isinstance(i, bool)
                or not isinstance(i, int)
                or not 0 <= i < len(target.layers)
                for i in self.layer_ids
            )
        ):
            raise ValueError("capture layers must be distinct valid decoder layer IDs")
        self.target = target.eval().requires_grad_(False)
        self.device = next(target.parameters()).device

    @classmethod
    def from_pretrained(cls, config, layer_ids):
        from transformers import AutoConfig, AutoModel

        from specforge.utils import get_local_device

        target_config = AutoConfig.from_pretrained(
            config.model.target_model_path,
            cache_dir=config.model.cache_dir,
            trust_remote_code=config.model.trust_remote_code,
        )
        if target_config.model_type != "qwen3":
            raise ValueError(
                "Transformers DFlash capture currently supports Qwen3 only"
            )
        # Preserve the draft's sampling RNG when constructing the frozen target.
        device = get_local_device()
        devices = [device] if device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            target, info = AutoModel.from_pretrained(
                config.model.target_model_path,
                config=target_config,
                dtype=getattr(torch, config.model.torch_dtype),
                attn_implementation="sdpa",
                cache_dir=config.model.cache_dir,
                trust_remote_code=config.model.trust_remote_code,
                output_loading_info=True,
            )
            unexpected = set(info.get("unexpected_keys", ())) - {"lm_head.weight"}
            if info.get("missing_keys") or info.get("mismatched_keys") or unexpected:
                raise ValueError(f"target backbone checkpoint mismatch: {info}")
            target = target.to(device)
        return cls(target, layer_ids)

    @torch.no_grad()
    def __call__(self, payload):
        # no_grad (not inference_mode): these constants are saved by the draft's
        # backward pass, which cannot save inference tensors.
        ids = torch.tensor(
            payload["input_ids"], dtype=torch.long, device=self.device
        ).unsqueeze(0)
        loss_mask = torch.tensor(
            payload["loss_mask"], dtype=torch.float32, device=self.device
        ).unsqueeze(0)
        if ids.ndim != 2 or ids.shape != loss_mask.shape or ids.shape[1] == 0:
            raise ValueError("expected a nonempty token sequence and aligned loss mask")
        selected, hooks = {}, []
        self.target.eval()
        try:
            for layer_id in self.layer_ids:

                def capture(_module, _inputs, output, index=layer_id):
                    selected[index] = (
                        output[0] if isinstance(output, tuple) else output
                    ).detach()

                hooks.append(
                    self.target.layers[layer_id].register_forward_hook(capture)
                )
            output = self.target(
                input_ids=ids,
                use_cache=False,
                output_hidden_states=False,
                return_dict=True,
            )
            last = output.last_hidden_state.detach()
            # HF hidden_states[layer_id + 1] for the final decoder layer is
            # post-final-norm, unlike that layer's raw hook output.
            selected[len(self.target.layers) - 1] = last
            aux = torch.cat([selected[i] for i in self.layer_ids], dim=-1)
            return {
                "input_ids": ids,
                "loss_mask": loss_mask,
                "hidden_states": aux,
                "target_last_hidden_states": last,
            }
        finally:
            for hook in hooks:
                hook.remove()

    def close(self):
        self.target = None
