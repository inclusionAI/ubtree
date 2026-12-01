# coding=utf-8
# Copyright 2026 The SpecForge team. All rights reserved.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy at http://www.apache.org/licenses/LICENSE-2.0
"""Native online training with an in-process frozen Transformers target.

The re-iterable source contains only tokenized prompt references. Every fetch
computes fresh GPU features on the training thread, immediately before draft
forward/backward. No persisted feature corpus or background producer exists.
"""

from __future__ import annotations

import hashlib
import json
import os

import torch.distributed as dist

from specforge.runtime.contracts import FeatureHandle, SampleRef
from specforge.runtime.control_plane import DataFlowController
from specforge.runtime.control_plane.metadata_store import NoOpMetadataStore
from specforge.runtime.data_plane import FeatureStore


class OnDemandFeatureStore(FeatureStore):
    get_returns_fresh_tensors = True

    def __init__(self, prompts, capture, *, run_id, strategy, required_features):
        self.prompts = prompts
        self.capture = capture
        self.run_id = run_id
        self.strategy = strategy
        self.required_features = frozenset(required_features)
        self.generation = 0

    def ref(self, index):
        return SampleRef(
            sample_id=str(index),
            run_id=self.run_id,
            source_task_id=str(index),
            feature_store_uri=f"transformers://{self.run_id}/{index}",
            feature_keys={},
            feature_specs={},
            strategy=self.strategy,
            metadata={"target_repr": "hidden_state"},
        )

    def consumer_device(self):
        return self.capture.device

    def get(self, sample_ref, *, device="cpu", names=None):
        if (
            sample_ref.run_id != self.run_id
            or sample_ref.strategy != self.strategy
            or sample_ref.feature_store_uri
            != self.ref(int(sample_ref.sample_id)).feature_store_uri
        ):
            raise ValueError("prompt ref belongs to another online run")
        index = int(sample_ref.sample_id)
        if not 0 <= index < len(self.prompts):
            raise ValueError("prompt index is outside the online source")
        tensors = self.capture(self.prompts[index]["payload"])
        missing = self.required_features - tensors.keys()
        if missing:
            raise ValueError(
                f"Transformers capture omitted required features: {sorted(missing)}"
            )
        if names is not None:
            tensors = {name: tensors[name] for name in names}
        tensors = {name: tensor.to(device=device) for name, tensor in tensors.items()}
        self.generation += 1
        return tensors, FeatureHandle(
            sample_ref.sample_id, self.generation, str(self.generation)
        )

    def release(self, handle, *, reason="consumed"):
        # Fresh returned tensors belong entirely to the caller; none are cached.
        pass

    def abort(self, sample_id, *, reason):
        pass

    def put(self, tensors, *, sample_id, metadata):
        raise NotImplementedError("on-demand online features cannot be prepopulated")

    def health(self):
        return {"resident_bytes": 0, "release_pending": 0}

    def close(self):
        self.capture.close()


def build_transformers_training_run(
    cfg, algorithm, bundle, *, prepare_prompts, launch_kwargs
):
    from specforge.algorithms.contracts import FeatureMode
    from specforge.launch import _assemble_trainer, _distributed_sampler_indices
    from specforge.training.assembly import _prompt_cache_key

    provider = algorithm.providers.transformers_for(cfg.model.input_modality)
    # Each rank has its own tokenization cache to avoid concurrent Arrow writers.
    # Jobs place the configured cache root on node-local /tmp; JSONL is shared.
    prompt_cfg = cfg.model_copy(deep=True)
    rank = dist.get_rank() if dist.is_initialized() else 0
    prompt_cfg.data.cache_dir = os.path.join(cfg.data.cache_dir, f"rank-{rank}")
    prompts = prepare_prompts(prompt_cfg)
    if not len(prompts):
        raise ValueError("online prompt source contains no usable training samples")
    # Hash actual prepared tokens/masks, not just paths. Every rank must agree.
    digest = hashlib.sha256()
    for prompt in prompts:
        digest.update(
            json.dumps(
                prompt["payload"], sort_keys=True, separators=(",", ":")
            ).encode()
        )
        digest.update(b"\n")
    signature = (len(prompts), digest.hexdigest())
    rank, world = (
        (dist.get_rank(), dist.get_world_size()) if dist.is_initialized() else (0, 1)
    )
    if world > 1:
        signatures = [None] * world
        dist.all_gather_object(signatures, signature)
        if any(item != signature for item in signatures):
            raise ValueError("trainer ranks disagree on prepared online prompts")
    capture = provider.build_capture(cfg, bundle)
    contract = algorithm.spec.feature_contract(
        FeatureMode.STREAMING, cfg.model.input_modality
    )
    store = OnDemandFeatureStore(
        prompts,
        capture,
        run_id=cfg.run_id,
        strategy=algorithm.name,
        required_features=contract.required_tensors,
    )

    def refs_for_epoch(epoch):
        return [
            store.ref(index)
            for index in _distributed_sampler_indices(
                len(prompts),
                dp_rank=rank,
                dp_size=world,
                seed=cfg.training.seed,
                epoch=epoch,
                shuffle=True,
            )
        ]

    kwargs = dict(launch_kwargs)
    kwargs.pop("modality")
    kwargs["dataloader_num_workers"] = 0  # no concurrent target/draft GPU work
    try:
        return _assemble_trainer(
            controller=DataFlowController(
                cfg.run_id,
                metadata_store=NoOpMetadataStore(),
                enable_sample_queue=False,
            ),
            store=store,
            ref_source={"refs": refs_for_epoch(0), "refs_for_epoch": refs_for_epoch},
            model=bundle.model,
            target_head=bundle.target_head,
            num_epochs=cfg.training.num_epochs,
            resume_from=cfg.training.resume_from,
            collate_fn=provider.build_collator(),
            durable_ack=False,
            checkpoint_extra={
                "online_backend": "transformers-qwen3-sdpa-v1",
                "online_prompt_digest": signature[1],
                "online_prompt_count": len(prompts),
                "online_prompt_recipe": _prompt_cache_key(
                    cfg, tokenizer=bundle.input_tools
                ),
                "online_sampler_seed": cfg.training.seed,
                "online_sampler_version": 1,
            },
            on_fit_finally=store.close,
            **kwargs,
        )
    except BaseException:
        store.close()
        raise
