"""One CUDA Graph for UBTree admission, CP scoring, pruning and visibility.

Adapted from flashflow-ubtree's academic runtime; no legacy two-graph fallback
or experimental builders are included. Per-depth topk has CUDA tie ordering;
global pruning is stable to preserve prefix closure at equal path scores.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import torch


def dflash_selector_body(selector, lm_head, hidden, anchor, *, candidate_k: int):
    """Return unary Top-K candidates and the complete normalized edge lattice."""

    unary_logits = lm_head(hidden)
    candidate_unary_logits, candidate_ids = torch.topk(
        unary_logits,
        k=int(candidate_k),
        dim=-1,
        largest=True,
        sorted=True,
    )
    edge_log_probs = selector.build_edge_log_prob_tensor(
        hidden,
        anchor,
        candidate_ids,
        unary_candidate_logits=candidate_unary_logits,
    )
    return candidate_ids, candidate_unary_logits, edge_log_probs


class _TreeGraphBuffers:
    """Static allocations and ancestor visibility for one captured tree."""

    def __init__(
        self,
        *,
        device: torch.device,
        depth_limit: int,
        candidate_count: int,
        budget: int,
        supertree_width: int,
        depth_bonus: float = 0.0,
    ) -> None:
        self.device = torch.device(device)
        self.depth_limit = int(depth_limit)
        self.candidate_count = int(candidate_count)
        self.budget = int(budget)
        self.supertree_width = int(supertree_width)
        self.depth_bonus = float(depth_bonus)
        if self.device.type != "cuda" or not torch.cuda.is_available():
            raise ValueError("The fused DFlash tree runtime requires CUDA.")
        if (
            min(
                self.depth_limit,
                self.candidate_count,
                self.budget,
                self.supertree_width,
            )
            <= 0
        ):
            raise ValueError("Fused DFlash tree dimensions must be positive.")
        if self.supertree_width > self.candidate_count:
            raise ValueError(
                "Fused DFlash tree runtime requires supertree_width <= candidate_count."
            )
        if not math.isfinite(self.depth_bonus) or self.depth_bonus > 0.0:
            raise ValueError(
                "Fused DFlash depth bonus must be nonpositive for prefix closure."
            )

        T, C, W = (
            self.depth_limit,
            self.candidate_count,
            self.supertree_width,
        )
        self.max_nodes = 1 + T * W
        self.selected_count = min(self.budget, T * W)
        self.query_count = 1 + self.selected_count
        d = self.device
        neg = torch.finfo(torch.float32).min

        self.anchor_in = torch.zeros(1, dtype=torch.long, device=d)
        self.tokens = torch.zeros(self.max_nodes, dtype=torch.long, device=d)
        self.parents = torch.full((self.max_nodes,), -1, dtype=torch.long, device=d)
        self.depths = torch.zeros(self.max_nodes, dtype=torch.long, device=d)
        self.candidate_indices = torch.full(
            (self.max_nodes,), -1, dtype=torch.long, device=d
        )
        self.path_scores = torch.full(
            (self.max_nodes,), neg, dtype=torch.float32, device=d
        )
        self.node_indices = torch.arange(self.max_nodes, dtype=torch.long, device=d)
        self.old_to_new = torch.empty(self.max_nodes, dtype=torch.long, device=d)
        self.visibility_buffer = torch.empty(
            (self.query_count, self.query_count), dtype=torch.bool, device=d
        )

        self._root_frontier_nodes = torch.zeros(W, dtype=torch.long, device=d)
        self._root_frontier_candidates = torch.zeros(W, dtype=torch.long, device=d)
        self._root_frontier_scores = torch.full(
            (W,), neg, dtype=torch.float32, device=d
        )
        self._root_frontier_scores[0] = 0.0
        self._depth_nodes = [
            torch.arange(
                1 + depth * W,
                1 + (depth + 1) * W,
                dtype=torch.long,
                device=d,
            )
            for depth in range(T)
        ]
        for depth in range(1, T + 1):
            self.depths[1 + (depth - 1) * W : 1 + depth * W] = depth
        self.path_scores[0] = 0.0

        self._graph = None

    def _visibility(self, query_parents: torch.LongTensor) -> torch.BoolTensor:
        visibility = self.visibility_buffer
        visibility.fill_(False)
        visibility.diagonal().fill_(True)
        rows = self.node_indices[: self.query_count]
        ancestors = query_parents.clone()
        for _ in range(self.depth_limit):
            valid = ancestors >= 0
            indices = ancestors.clamp_min(0)
            current = visibility[rows, indices]
            visibility.index_put_((rows, indices), current | valid)
            ancestors = torch.where(
                valid, query_parents.index_select(0, indices), ancestors
            )
        return visibility


class DFlashUnifiedSelectorTreeGraph(_TreeGraphBuffers):
    """One CUDA graph for the parallel selector and complete pruned tree.

    This runtime is deliberately specific to the DFlash/UBTree dense lattice:
    every speculative depth exposes its unary candidates and CP transition row
    before tree search starts.  The graph therefore captures LM-head admission,
    all-depth edge scoring, fixed-width expansion, stable global pruning, parent
    remapping, and visibility construction as one replay.  Sequential AR tree
    heads cannot use this dataflow because each depth depends on tokens selected
    at the preceding depth.
    """

    def __init__(
        self,
        selector,
        lm_head,
        *,
        device: torch.device,
        positions: int,
        hidden_size: int,
        hidden_dtype: torch.dtype,
        candidate_k: int,
        budget: int,
        supertree_width: int,
        depth_bonus: float = 0.0,
    ) -> None:
        self.selector = selector
        self.lm_head = lm_head
        self.positions = int(positions)
        self.hidden_size = int(hidden_size)
        if self.positions <= 0 or self.hidden_size <= 0:
            raise ValueError("Unified DFlash selector dimensions must be positive.")
        super().__init__(
            device=device,
            depth_limit=self.positions,
            candidate_count=int(candidate_k),
            budget=budget,
            supertree_width=supertree_width,
            depth_bonus=depth_bonus,
        )
        materialize_hidden_projection = getattr(
            self.selector, "materialize_hidden_projection_cache", None
        )
        if materialize_hidden_projection is not None:
            materialize_hidden_projection()
        self.hidden_in = torch.zeros(
            (self.positions, self.hidden_size),
            dtype=hidden_dtype,
            device=self.device,
        )
        self._out = None
        self._capture_unified()

    def _unified_body(self):
        candidate_ids, candidate_unary_logits, edge_log_probs = dflash_selector_body(
            self.selector,
            self.lm_head,
            self.hidden_in,
            self.anchor_in,
            candidate_k=self.candidate_count,
        )

        C, W = self.candidate_count, self.supertree_width
        self.tokens[0].copy_(self.anchor_in[0])
        frontier_nodes = self._root_frontier_nodes
        frontier_candidates = self._root_frontier_candidates
        frontier_scores = self._root_frontier_scores
        for depth in range(self.depth_limit):
            rows = edge_log_probs[depth].index_select(0, frontier_candidates)
            path_scores = frontier_scores.unsqueeze(1) + rows
            selected_scores, selected_flat = torch.topk(
                path_scores.reshape(-1),
                k=W,
                largest=True,
                sorted=True,
            )
            parent_positions = torch.div(selected_flat, C, rounding_mode="floor")
            successor_indices = selected_flat.remainder(C)
            start = 1 + depth * W
            end = start + W
            self.parents[start:end].copy_(
                frontier_nodes.index_select(0, parent_positions)
            )
            self.tokens[start:end].copy_(
                candidate_ids[depth].index_select(0, successor_indices)
            )
            self.candidate_indices[start:end].copy_(successor_indices)
            self.path_scores[start:end].copy_(selected_scores)
            frontier_nodes = self._depth_nodes[depth]
            frontier_candidates = successor_indices
            frontier_scores = selected_scores

        adjusted = self.path_scores[1:] + self.depth_bonus * self.depths[1:].float()
        selected_old = torch.argsort(adjusted, descending=True, stable=True)[
            : self.selected_count
        ].add(1)
        selected_old = torch.sort(selected_old).values
        query_old = torch.cat((self.node_indices[:1], selected_old))
        query_parent_old = self.parents.index_select(0, query_old)
        query_tokens = self.tokens.index_select(0, query_old)
        query_depths = self.depths.index_select(0, query_old)
        query_candidates = self.candidate_indices.index_select(0, query_old)
        query_paths = self.path_scores.index_select(0, query_old)

        self.old_to_new.fill_(-1)
        self.old_to_new.scatter_(
            0,
            query_old,
            torch.arange(self.query_count, dtype=torch.long, device=self.device),
        )
        query_parents = self.old_to_new.index_select(0, query_parent_old.clamp_min(0))
        root_mask = self.node_indices[: self.query_count] == 0
        query_parents = torch.where(
            root_mask,
            torch.full_like(query_parents, -1),
            query_parents,
        )
        visibility = self._visibility(query_parents)
        return (
            candidate_ids,
            candidate_unary_logits,
            edge_log_probs,
            query_parents,
            query_tokens,
            query_depths,
            query_candidates,
            query_paths,
            visibility,
        )

    def _capture_unified(self) -> None:
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream), torch.inference_mode():
            for _ in range(3):
                self._unified_body()
        torch.cuda.current_stream(self.device).wait_stream(stream)
        torch.cuda.synchronize(self.device)
        self._graph = torch.cuda.CUDAGraph()
        with torch.inference_mode(), torch.cuda.graph(self._graph):
            self._out = self._unified_body()

    @torch.inference_mode()
    def run(self, hidden: torch.Tensor, anchor: torch.LongTensor):
        expected_hidden = (self.positions, self.hidden_size)
        if tuple(hidden.shape) != expected_hidden:
            raise ValueError(
                "Unified DFlash selector hidden shape mismatch: expected "
                f"{expected_hidden}, got {tuple(hidden.shape)}."
            )
        self.hidden_in.copy_(hidden)
        self.anchor_in.copy_(anchor.reshape(-1)[0])
        self._graph.replay()
        (
            candidate_ids,
            candidate_unary_logits,
            edge_log_probs,
            query_parents,
            query_tokens,
            query_depths,
            query_candidates,
            query_paths,
            visibility,
        ) = self._out

        packed = (
            torch.cat(
                (
                    query_parents.float(),
                    query_tokens.float(),
                    query_depths.float(),
                    query_candidates.float(),
                    query_paths,
                )
            )
            .detach()
            .cpu()
        )
        chunks = packed.split(self.query_count)
        parents = [int(value) for value in chunks[0].tolist()]
        token_values = [int(value) for value in chunks[1].tolist()]
        depth_values = [int(value) for value in chunks[2].tolist()]
        candidate_values = [int(value) for value in chunks[3].tolist()]
        path_values = [float(value) for value in chunks[4].tolist()]
        if parents[0] != -1 or any(parent < 0 for parent in parents[1:]):
            raise RuntimeError("Unified DFlash tree is not prefix closed.")
        child_maps: list[dict[int, int]] = [{} for _ in range(self.query_count)]
        for node_index in range(1, self.query_count):
            child_maps[parents[node_index]][token_values[node_index]] = node_index

        tree = SimpleNamespace(
            token_ids=query_tokens,
            parents=parents,
            depths=query_depths,
            depths_cpu=depth_values,
            child_maps=child_maps,
            path_scores=path_values,
            adjusted_scores=path_values,
            candidate_indices=candidate_values,
            visibility=visibility,
            token_values=token_values,
            gpu_builder_stats={
                "supertree_node_count": int(self.depth_limit * self.supertree_width),
                "selected_node_count": int(self.selected_count),
                "graph_replay_layers": int(self.depth_limit),
                "eager_layers": 0,
                "fused_graph_replays": 1,
                "unified_selector_tree_replays": 1,
            },
        )
        return candidate_ids, candidate_unary_logits, edge_log_probs, tree
