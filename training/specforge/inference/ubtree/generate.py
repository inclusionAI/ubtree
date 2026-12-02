"""Batch-one, lossless UBTree verification for full-attention HF targets.

Only target samples are committed. The selector proposes a tree, not an
accept/reject distribution. A target sample at each visited node therefore has
exactly the autoregressive conditional distribution, at any temperature.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import torch
from transformers.cache_utils import DynamicCache

from specforge.inference.ubtree.fused import DFlashUnifiedSelectorTreeGraph
from specforge.inference.ubtree.tree import (
    BigramTreeVerifyBuffers,
    SelectedHiddenCollector,
    build_bigram_tree_cpu,
    compact_dynamic_tree_cache,
    follow_verified_tree,
)


@dataclass
class GenerationResult:
    output_ids: torch.Tensor
    acceptance_lengths: list[int]
    decode_seconds: float
    decode_tokens: int


def sample(logits, temperature):
    if temperature == 0:
        return logits.argmax(-1)
    probs = torch.softmax(logits.float() / temperature, dim=-1)
    return torch.multinomial(probs.reshape(-1, probs.shape[-1]), 1).reshape(
        logits.shape[:-1]
    )


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _validate(input_ids, max_new_tokens, temperature):
    if input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.shape[1] == 0:
        raise ValueError("UBTree requires one nonempty, unpadded prompt")
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must be nonnegative")
    if not math.isfinite(temperature) or temperature < 0:
        raise ValueError("temperature must be finite and nonnegative")


@torch.inference_mode()
def generate(
    draft,
    target,
    input_ids,
    *,
    max_new_tokens=2048,
    stop_token_ids=None,
    temperature=0.0,
    use_cuda_graph=True,
):
    """Decode with K/W/B from the checkpoint (paper: 64/12/64).

    Timing excludes prefill and its first token for both this function and AR.
    The numerator counts *only newly emitted tokens* in that window. CUDA graph
    capture is outside the timer and reused across requests; no tail fallback
    switches to another algorithm. The full fixed-depth tree is verified even
    on the last round, and only the requested output prefix is committed.
    """
    _validate(input_ids, max_new_tokens, temperature)
    if max_new_tokens == 0:
        return GenerationResult(input_ids.clone(), [], 0.0, 0)
    if draft.training or target.training:
        raise ValueError("target and draft must be in eval mode")
    if getattr(target.config, "sliding_window", None):
        raise ValueError("UBTree verification requires a full-attention target")
    device = input_ids.device
    embedding = target.get_input_embeddings()
    selector = draft.bigram_selector
    metadata = draft.config.dflash_config["bigram_selector"]
    budget = int(metadata.get("tree_budget", 64))
    width = int(metadata.get("tree_supertree_width", 12))
    bonus = float(metadata.get("tree_depth_bonus", 0.0))
    selector.materialize_factor_cache(embedding.weight)
    graph = None
    if use_cuda_graph:
        # State versions prevent replay of stale captured projections after a
        # load_state_dict or an in-place update, even when eval() is unchanged.
        signature = (
            id(target.lm_head),
            id(embedding.weight),
            embedding.weight._version,
            target.lm_head.weight._version,
            tuple(p._version for p in selector.parameters()),
            str(device),
            embedding.weight.dtype,
            budget,
            width,
            bonus,
        )
        cached = getattr(draft, "_ubtree_graph", None)
        if cached is None or cached[0] != signature:
            graph = DFlashUnifiedSelectorTreeGraph(
                selector,
                target.lm_head,
                device=device,
                positions=draft.block_size - 1,
                hidden_size=embedding.weight.shape[1],
                hidden_dtype=embedding.weight.dtype,
                candidate_k=selector.candidate_k,
                budget=budget,
                supertree_width=width,
                depth_bonus=bonus,
            )
            draft._ubtree_graph = (signature, graph)
        else:
            graph = cached[1]
    prefix = input_ids.shape[1]
    limit = prefix + max_new_tokens
    ids = torch.full(
        (1, limit + draft.block_size + 1),
        draft.mask_token_id,
        device=device,
        dtype=torch.long,
    )
    ids[:, :prefix] = input_ids
    positions = torch.arange(ids.shape[1], device=device).unsqueeze(0)
    target_cache, draft_cache = DynamicCache(), DynamicCache()
    buffers = BigramTreeVerifyBuffers.allocate(
        device=device,
        dtype=embedding.weight.dtype,
        max_query_length=budget + 1,
        max_total_length=limit + budget + 1,
    )
    stops = set(stop_token_ids or [])
    lengths = []
    with SelectedHiddenCollector(target, draft.target_layer_ids) as collector:
        output = target(
            input_ids, past_key_values=target_cache, use_cache=True, logits_to_keep=1
        )
        target_hidden = collector.cat()
        anchor = int(sample(output.logits[:, -1], temperature).item())
        ids[0, prefix] = anchor
        emitted = prefix + 1
        if anchor in stops or max_new_tokens == 1:
            return GenerationResult(ids[:, :emitted].clone(), [], 0.0, 0)
        start = prefix
        synchronize(device)
        begin = time.perf_counter()
        while emitted < limit:
            noise_ids = torch.full(
                (1, draft.block_size),
                draft.mask_token_id,
                device=device,
                dtype=torch.long,
            )
            noise_ids[0, 0] = ids[0, start]
            hidden = draft(
                target_hidden=target_hidden,
                noise_embedding=embedding(noise_ids),
                position_ids=positions[
                    :, draft_cache.get_seq_length() : start + draft.block_size
                ],
                past_key_values=draft_cache,
                use_cache=True,
                is_causal=False,
            )[0, -(draft.block_size - 1) :]
            draft_cache.crop(start)
            if graph is not None:
                _, _, _, tree = graph.run(hidden, ids[:, start])
            else:
                unary, candidates = target.lm_head(hidden).topk(
                    selector.candidate_k, dim=-1
                )
                edges = selector.build_edge_log_prob_tensor(
                    hidden, ids[:, start], candidates, unary_candidate_logits=unary
                )
                tree = build_bigram_tree_cpu(
                    anchor_token=ids[:, start],
                    candidate_ids=candidates,
                    edge_log_probs=edges,
                    budget=budget,
                    builder="pruned",
                    supertree_width=width,
                    depth_bonus=bonus,
                )
            query, position_ids, mask = buffers.prepare(tree=tree, context_len=start)
            collector.clear()
            output = target(
                query,
                position_ids=position_ids,
                attention_mask=mask,
                past_key_values=target_cache,
                use_cache=True,
            )
            keep, next_token = follow_verified_tree(
                tree.child_maps, sample(output.logits, temperature)
            )
            # Root was emitted by prefill/the preceding round. New output is
            # the matched non-root path followed by one target bonus token.
            new_tokens = [tree.token_values[i] for i in keep[1:]] + [next_token]
            new_tokens = new_tokens[: limit - emitted]
            for index, token in enumerate(new_tokens):
                if token in stops:
                    new_tokens = new_tokens[: index + 1]
                    break
            ids[0, emitted : emitted + len(new_tokens)] = torch.tensor(
                new_tokens, device=device
            )
            emitted += len(new_tokens)
            lengths.append(len(new_tokens))  # matched tokens + target bonus
            if emitted >= limit or new_tokens[-1] in stops:
                break
            keep_tensor = torch.tensor(keep, dtype=torch.long, device=device)
            compact_dynamic_tree_cache(
                target_cache, context_len=start, keep_query_indices=keep
            )
            target_hidden = collector.index_select_cat(1, keep_tensor)
            start += len(keep)
        synchronize(device)
        elapsed = time.perf_counter() - begin
    return GenerationResult(
        ids[:, :emitted].clone(), lengths, elapsed, emitted - prefix - 1
    )


@torch.inference_mode()
def autoregressive(
    target, input_ids, *, max_new_tokens=2048, stop_token_ids=None, temperature=0.0
):
    """Paired baseline with exactly the same prefill-excluded timing window."""
    _validate(input_ids, max_new_tokens, temperature)
    if max_new_tokens == 0:
        return GenerationResult(input_ids.clone(), [], 0.0, 0)
    cache = DynamicCache()
    output = target(input_ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
    token = sample(output.logits[:, -1], temperature)
    tokens = [token]
    stops = set(stop_token_ids or [])
    if int(token.item()) in stops or max_new_tokens == 1:
        return GenerationResult(
            torch.cat([input_ids, token[:, None]], dim=1), [], 0.0, 0
        )
    synchronize(input_ids.device)
    begin = time.perf_counter()
    while len(tokens) < max_new_tokens:
        output = target(
            token[:, None], past_key_values=cache, use_cache=True, logits_to_keep=1
        )
        token = sample(output.logits[:, -1], temperature)
        tokens.append(token)
        if int(token.item()) in stops:
            break
    synchronize(input_ids.device)
    elapsed = time.perf_counter() - begin
    return GenerationResult(
        torch.cat([input_ids, torch.stack(tokens, dim=1)], dim=1),
        [1] * (len(tokens) - 1),
        elapsed,
        len(tokens) - 1,
    )
