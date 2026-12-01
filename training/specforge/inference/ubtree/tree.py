"""UBTree reference search, packed verification and DynamicCache compaction.

Adapted from flashflow-ubtree; unused RePlaid and experimental GPU builders
are deliberately not included.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Optional

import numpy as np
import torch
from transformers import DynamicCache
from transformers.cache_utils import Cache


def _pack_tree_inputs_to_cpu(
    *,
    anchor_token: torch.Tensor,
    candidate_ids: torch.Tensor,
    candidate_valid: torch.Tensor,
    edge_log_probs: torch.Tensor,
    edge_witnesses: Optional[torch.Tensor],
    diagnostic_tensors: Optional[list[torch.Tensor]],
) -> tuple[
    int,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    Optional[np.ndarray],
    list[np.ndarray],
]:
    """Move the complete tree lattice to CPU with one blocking D2H transfer."""

    depth, candidate_count = candidate_ids.shape
    edge_count = depth * candidate_count * candidate_count
    candidate_elements = depth * candidate_count
    parts = [
        anchor_token.reshape(-1)[:1].float(),
        candidate_ids.reshape(-1).float(),
        candidate_valid.reshape(-1).float(),
        edge_log_probs.reshape(-1).float(),
    ]
    if edge_witnesses is not None:
        parts.append(edge_witnesses.reshape(-1).float())
    diagnostic_sizes = []
    for tensor in diagnostic_tensors or []:
        diagnostic_sizes.append(int(tensor.numel()))
        parts.append(tensor.reshape(-1).float())
    packed = torch.cat(parts).detach().cpu().numpy()

    offset = 0
    anchor = int(packed[offset])
    offset += 1
    candidates = (
        packed[offset : offset + candidate_elements]
        .astype(np.int64, copy=False)
        .reshape(depth, candidate_count)
    )
    offset += candidate_elements
    valid = (
        packed[offset : offset + candidate_elements]
        .astype(np.bool_, copy=False)
        .reshape(depth, candidate_count)
    )
    offset += candidate_elements
    edges = (
        packed[offset : offset + edge_count]
        .astype(np.float32, copy=False)
        .reshape(depth, candidate_count, candidate_count)
    )
    offset += edge_count
    witnesses = None
    if edge_witnesses is not None:
        witnesses = (
            packed[offset : offset + edge_count]
            .astype(np.int64, copy=False)
            .reshape(depth, candidate_count, candidate_count)
        )
        offset += edge_count
    diagnostics = []
    for size in diagnostic_sizes:
        diagnostics.append(packed[offset : offset + size])
        offset += size
    if offset != packed.size:
        raise RuntimeError(
            f"Packed tree payload parse mismatch: consumed {offset}, got {packed.size}."
        )
    return anchor, candidates, valid, edges, witnesses, diagnostics


def build_tree_visibility_cpu(parents: list[int]) -> torch.BoolTensor:
    """Construct prefix visibility on CPU, avoiding one GPU launch per node."""

    visibility = np.zeros((len(parents), len(parents)), dtype=np.bool_)
    visibility[0, 0] = True
    for node_index in range(1, len(parents)):
        parent_index = int(parents[node_index])
        visibility[node_index, :node_index] = visibility[parent_index, :node_index]
        visibility[node_index, node_index] = True
    return torch.from_numpy(visibility)


def build_bigram_tree_cpu(
    *,
    anchor_token: torch.LongTensor,
    candidate_ids: torch.LongTensor,
    edge_log_probs: torch.Tensor,
    budget: int,
    builder: str,
    supertree_width: int,
    depth_bonus: float = 0.0,
    candidate_valid: Optional[torch.BoolTensor] = None,
    edge_witnesses: Optional[torch.LongTensor] = None,
    predecessor_valid: Optional[torch.BoolTensor] = None,
    candidate_union_sizes: Optional[torch.LongTensor] = None,
    nucleus_truncated: Optional[torch.BoolTensor] = None,
) -> SimpleNamespace:
    """Build the legacy fixed/pruned topology after one lattice D2H transfer.

    The topology contract matches the existing DFlash/RePlaid builders.  Ties
    use the explicit deterministic key ``(-score, flattened_edge_index)``;
    CUDA ``topk`` does not specify a stable tie order, which is why this helper
    remains behind an explicit opt-in flag.
    """

    if builder not in {"fixed", "pruned"}:
        raise ValueError("tree builder must be 'fixed' or 'pruned'.")
    budget = int(budget)
    supertree_width = int(supertree_width)
    depth_bonus = float(depth_bonus)
    if budget <= 0:
        raise ValueError("tree budget must be positive.")
    if supertree_width <= 0:
        raise ValueError("tree supertree_width must be positive.")
    if not math.isfinite(depth_bonus) or depth_bonus > 0.0:
        raise ValueError("tree depth_bonus must be finite and non-positive.")
    if candidate_ids.ndim != 2 or edge_log_probs.ndim != 3:
        raise ValueError("candidate IDs and edge log probabilities must be rank 2/3.")
    depth_limit, candidate_count = candidate_ids.shape
    expected_edges = (depth_limit, candidate_count, candidate_count)
    if tuple(edge_log_probs.shape) != expected_edges:
        raise ValueError(
            f"Expected edge table shape {expected_edges}, got {tuple(edge_log_probs.shape)}."
        )
    if candidate_valid is None:
        candidate_valid = torch.ones_like(candidate_ids, dtype=torch.bool)
    if tuple(candidate_valid.shape) != tuple(candidate_ids.shape):
        raise ValueError("candidate_valid must match candidate_ids.")
    if edge_witnesses is not None and tuple(edge_witnesses.shape) != expected_edges:
        raise ValueError("edge_witnesses must match edge_log_probs.")
    diagnostic_values = (
        predecessor_valid,
        candidate_union_sizes,
        nucleus_truncated,
    )
    has_diagnostics = any(value is not None for value in diagnostic_values)
    if has_diagnostics and not all(value is not None for value in diagnostic_values):
        raise ValueError("Optimized selector diagnostics must be supplied together.")
    if has_diagnostics:
        if tuple(predecessor_valid.shape) != tuple(candidate_ids.shape):
            raise ValueError("predecessor_valid must match candidate_ids.")
        if tuple(candidate_union_sizes.shape) != (depth_limit,):
            raise ValueError("candidate_union_sizes must have one value per depth.")
        if nucleus_truncated.ndim != 2 or nucleus_truncated.shape[-1] != depth_limit:
            raise ValueError("nucleus_truncated must have shape [noises, depth].")

    device = candidate_ids.device
    anchor, candidates, valid, edges, witnesses, diagnostics = _pack_tree_inputs_to_cpu(
        anchor_token=anchor_token,
        candidate_ids=candidate_ids,
        candidate_valid=candidate_valid,
        edge_log_probs=edge_log_probs,
        edge_witnesses=edge_witnesses,
        diagnostic_tensors=(list(diagnostic_values) if has_diagnostics else None),
    )

    tokens = [anchor]
    parents = [-1]
    depths = [0]
    candidate_indices = [-1]
    path_scores: list[np.float32] = [np.float32(0.0)]
    adjusted_scores: list[np.float32] = [np.float32(0.0)]
    node_witnesses = [-1]
    frontier = [0]
    node_limit = budget if builder == "fixed" else int(supertree_width) * depth_limit

    for depth in range(1, depth_limit + 1):
        if not frontier or len(tokens) - 1 >= node_limit:
            break
        parent_candidates = np.asarray(
            [0 if depth == 1 else candidate_indices[parent] for parent in frontier],
            dtype=np.int64,
        )
        rows = edges[depth - 1, parent_candidates].copy()
        parent_scores = np.asarray(
            [path_scores[parent] for parent in frontier], dtype=np.float32
        )
        scores = rows + parent_scores[:, None]
        valid_successors = valid[depth - 1]
        scores[:, ~valid_successors] = np.float32(-np.inf)

        remaining = node_limit - (len(tokens) - 1)
        if builder == "fixed":
            remaining_depths = max(1, depth_limit - depth + 1)
            quota = math.ceil(remaining / remaining_depths)
        else:
            quota = supertree_width
        valid_edge_count = int(valid_successors.sum()) * len(frontier)
        quota = min(int(quota), remaining, valid_edge_count)
        if quota <= 0:
            break

        flat = scores.reshape(-1)
        flat_indices = np.arange(flat.size, dtype=np.int64)
        selected = np.lexsort((flat_indices, -flat))[:quota]
        successor_count = int(scores.shape[1])
        next_frontier = []
        for flat_index in selected.tolist():
            parent_slot = int(flat_index) // successor_count
            successor_index = int(flat_index) % successor_count
            if not bool(valid_successors[successor_index]):
                continue
            parent_node = frontier[parent_slot]
            tokens.append(int(candidates[depth - 1, successor_index]))
            parents.append(parent_node)
            depths.append(depth)
            candidate_indices.append(successor_index)
            path_scores.append(np.float32(flat[flat_index]))
            adjusted_scores.append(
                np.float32(float(flat[flat_index]) + depth_bonus * depth)
            )
            node_witnesses.append(
                -1
                if witnesses is None
                else int(
                    witnesses[
                        depth - 1,
                        int(parent_candidates[parent_slot]),
                        successor_index,
                    ]
                )
            )
            next_frontier.append(len(tokens) - 1)
        frontier = next_frontier

    if builder == "pruned" and len(tokens) - 1 > budget:
        chosen = sorted(
            range(1, len(tokens)),
            key=lambda index: (-float(adjusted_scores[index]), index),
        )[:budget]
        chosen_set = {0, *chosen}
        if any(parents[index] not in chosen_set for index in chosen):
            raise RuntimeError("Pruned optimized bigram tree is not prefix closed.")
        chosen = sorted(chosen)
        remap = {old: new for new, old in enumerate([0, *chosen])}
        tokens = [tokens[0], *[tokens[index] for index in chosen]]
        depths = [depths[0], *[depths[index] for index in chosen]]
        candidate_indices = [
            candidate_indices[0],
            *[candidate_indices[index] for index in chosen],
        ]
        path_scores = [path_scores[0], *[path_scores[index] for index in chosen]]
        adjusted_scores = [
            adjusted_scores[0],
            *[adjusted_scores[index] for index in chosen],
        ]
        node_witnesses = [
            node_witnesses[0],
            *[node_witnesses[index] for index in chosen],
        ]
        parents = [-1, *[remap[parents[index]] for index in chosen]]

    child_maps: list[dict[int, int]] = [dict() for _ in tokens]
    for node_index in range(1, len(tokens)):
        child_maps[parents[node_index]][tokens[node_index]] = node_index

    metadata_cpu = torch.tensor(
        [tokens, depths, candidate_indices, node_witnesses], dtype=torch.long
    )
    metadata = metadata_cpu.to(device=device)
    selector_metric_values = None
    if has_diagnostics:
        predecessor_valid_cpu = (
            diagnostics[0]
            .reshape(depth_limit, candidate_count)
            .astype(np.bool_, copy=False)
        )
        union_sizes_cpu = diagnostics[1]
        nucleus_truncated_cpu = diagnostics[2]
        candidate_counts = valid.sum(axis=-1, dtype=np.int64)
        predecessor_counts = predecessor_valid_cpu.sum(axis=-1, dtype=np.int64)
        noise_count = int(nucleus_truncated.shape[0])
        selector_metric_values = {
            "selector_edge_noise_scores": int(
                (predecessor_counts * candidate_counts).sum() * noise_count
            ),
            "candidate_tokens": int(candidate_counts.sum()),
            "preprune_candidate_tokens": int(union_sizes_cpu.sum()),
            "nucleus_kmax_truncations": int(nucleus_truncated_cpu.sum()),
            "mean_candidate_size": float(candidate_counts.mean()),
            "mean_preprune_candidate_size": float(union_sizes_cpu.mean()),
            "mean_nucleus_kmax_truncation_rate": float(nucleus_truncated_cpu.mean()),
        }
    return SimpleNamespace(
        token_ids=metadata[0],
        parents=parents,
        depths=metadata[1],
        depths_cpu=depths,
        child_maps=child_maps,
        path_scores=[float(value) for value in path_scores],
        adjusted_scores=[float(value) for value in adjusted_scores],
        candidate_indices=candidate_indices,
        node_witnesses=node_witnesses,
        visibility_cpu=build_tree_visibility_cpu(parents),
        token_values=tokens,
        selector_metric_values=selector_metric_values,
    )


@dataclass
class BigramTreeVerifyBuffers:
    """Reusable packed-tree inputs and dense attention-mask storage."""

    verify_input_ids: torch.LongTensor
    verify_position_ids: torch.LongTensor
    attention_mask: torch.Tensor
    visibility: torch.BoolTensor
    previous_tree_start: int = 0
    previous_tree_length: int = 0

    @classmethod
    def allocate(
        cls,
        *,
        device: torch.device,
        dtype: torch.dtype,
        max_query_length: int,
        max_total_length: int,
    ) -> "BigramTreeVerifyBuffers":
        max_query_length = int(max_query_length)
        max_total_length = int(max_total_length)
        return cls(
            verify_input_ids=torch.empty(
                (1, max_query_length), dtype=torch.long, device=device
            ),
            verify_position_ids=torch.empty(
                (1, max_query_length), dtype=torch.long, device=device
            ),
            attention_mask=torch.zeros(
                (1, 1, max_query_length, max_total_length),
                dtype=dtype,
                device=device,
            ),
            visibility=torch.empty(
                (max_query_length, max_query_length),
                dtype=torch.bool,
                device=device,
            ),
        )

    def prepare(
        self,
        *,
        tree: SimpleNamespace,
        context_len: int,
    ) -> tuple[torch.LongTensor, torch.LongTensor, torch.Tensor]:
        query_len = int(tree.token_ids.numel())
        total_len = int(context_len) + query_len
        if query_len > self.verify_input_ids.shape[1]:
            raise ValueError("Tree query exceeds the optimized verify buffer.")
        if total_len > self.attention_mask.shape[-1]:
            raise ValueError("Tree KV length exceeds the optimized attention buffer.")

        if self.previous_tree_length > 0:
            self.attention_mask[
                0,
                0,
                : self.previous_tree_length,
                self.previous_tree_start : self.previous_tree_start
                + self.previous_tree_length,
            ] = 0

        visibility = self.visibility[:query_len, :query_len]
        if hasattr(tree, "visibility"):
            visibility.copy_(tree.visibility, non_blocking=False)
        else:
            visibility.copy_(tree.visibility_cpu, non_blocking=False)
        tree_block = self.attention_mask[0, 0, :query_len, int(context_len) : total_len]
        tree_block.fill_(torch.finfo(self.attention_mask.dtype).min)
        tree_block.masked_fill_(visibility, 0)

        input_ids = self.verify_input_ids[:, :query_len]
        input_ids.copy_(tree.token_ids.unsqueeze(0), non_blocking=False)
        position_ids = self.verify_position_ids[:, :query_len]
        position_ids.copy_(tree.depths.unsqueeze(0), non_blocking=False)
        position_ids.add_(int(context_len))

        self.previous_tree_start = int(context_len)
        self.previous_tree_length = query_len
        return (
            input_ids,
            position_ids,
            self.attention_mask[:, :, :query_len, :total_len],
        )


def follow_verified_tree(
    child_maps: list[dict[int, int]], posterior: torch.Tensor
) -> tuple[list[int], int]:
    """Transfer posterior IDs once, then follow the accepted path on CPU."""

    posterior_tokens = posterior.reshape(-1).detach().cpu().tolist()
    accepted_indices = [0]
    current_index = 0
    next_token = int(posterior_tokens[current_index])
    while next_token in child_maps[current_index]:
        current_index = child_maps[current_index][next_token]
        accepted_indices.append(current_index)
        next_token = int(posterior_tokens[current_index])
    return accepted_indices, next_token


def _compact_appended_window(
    cache_tensor: torch.Tensor,
    context_len: int,
    keep_relative: torch.LongTensor,
) -> None:
    query_len = int(cache_tensor.shape[-2]) - int(context_len)
    if query_len <= 0:
        return
    keep_count = int(keep_relative.numel())
    if keep_count == 0:
        return
    selected = cache_tensor.narrow(-2, int(context_len), query_len).index_select(
        -2, keep_relative
    )
    cache_tensor.narrow(-2, int(context_len), keep_count).copy_(selected)


def compact_dynamic_tree_cache(
    target_cache: Cache,
    *,
    context_len: int,
    keep_query_indices: list[int],
) -> None:
    """Compact one packed tree window with one keep tensor per device."""

    if not isinstance(target_cache, DynamicCache):
        raise TypeError("Optimized tree verification requires DynamicCache.")
    is_sliding = getattr(target_cache, "is_sliding", None)
    sliding_enabled = (
        bool(is_sliding)
        if isinstance(is_sliding, bool)
        else is_sliding is not None and any(is_sliding)
    )
    if sliding_enabled:
        raise ValueError("Optimized tree verification does not support sliding cache.")
    if not keep_query_indices:
        target_cache.crop(int(context_len))
        return
    if all(index == offset for offset, index in enumerate(keep_query_indices)):
        target_cache.crop(int(context_len) + len(keep_query_indices))
        return

    keep_by_device: dict[torch.device, torch.LongTensor] = {}

    def keep_for(device: torch.device) -> torch.LongTensor:
        if device not in keep_by_device:
            keep_by_device[device] = torch.tensor(
                keep_query_indices, dtype=torch.long, device=device
            )
        return keep_by_device[device]

    if hasattr(target_cache, "key_cache") and hasattr(target_cache, "value_cache"):
        for keys, values in zip(
            target_cache.key_cache, target_cache.value_cache, strict=True
        ):
            keep = keep_for(keys.device)
            _compact_appended_window(keys, int(context_len), keep)
            _compact_appended_window(values, int(context_len), keep)
    elif hasattr(target_cache, "layers"):
        for layer in target_cache.layers:
            if not hasattr(layer, "keys") or layer.keys is None:
                continue
            keep = keep_for(layer.keys.device)
            _compact_appended_window(layer.keys, int(context_len), keep)
            _compact_appended_window(layer.values, int(context_len), keep)
    else:
        for layer_index in range(len(target_cache)):
            keys, values = target_cache[layer_index]
            keep = keep_for(keys.device)
            _compact_appended_window(keys, int(context_len), keep)
            _compact_appended_window(values, int(context_len), keep)
    target_cache.crop(int(context_len) + len(keep_query_indices))


class SelectedHiddenCollector:
    """Collect only target decoder layers consumed by the drafter."""

    def __init__(self, target: torch.nn.Module, layer_ids: list[int]) -> None:
        self.target = target
        self.layer_ids = [int(layer_id) for layer_id in layer_ids]
        self.handles = []
        self.states: dict[int, torch.Tensor] = {}

    def __enter__(self) -> "SelectedHiddenCollector":
        layers = self.target.model.layers
        for layer_id in self.layer_ids:
            self.handles.append(
                layers[layer_id].register_forward_hook(self._hook(layer_id))
            )
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

    def _hook(self, layer_id: int):
        def collect(_module, _inputs, output) -> None:
            self.states[layer_id] = output[0] if isinstance(output, tuple) else output

        return collect

    def cat(self) -> torch.Tensor:
        missing = [
            layer_id for layer_id in self.layer_ids if layer_id not in self.states
        ]
        if missing:
            raise RuntimeError(f"Target hidden collector missed layers {missing}.")
        return torch.cat([self.states[layer_id] for layer_id in self.layer_ids], dim=-1)

    def index_select_cat(self, dim: int, index: torch.LongTensor) -> torch.Tensor:
        missing = [
            layer_id for layer_id in self.layer_ids if layer_id not in self.states
        ]
        if missing:
            raise RuntimeError(f"Target hidden collector missed layers {missing}.")
        selected = [
            self.states[layer_id].index_select(dim, index)
            for layer_id in self.layer_ids
        ]
        return selected[0] if len(selected) == 1 else torch.cat(selected, dim=-1)

    def clear(self) -> None:
        self.states.clear()
