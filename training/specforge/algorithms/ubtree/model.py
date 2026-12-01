"""Native UBTree training on SpecForge's shared DFlash block preparation."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from specforge.algorithms.common.dflash_family_model import OnlineDFlashModel
from specforge.core.chunking import checkpointed_chunk_reduce
from specforge.core.ubtree import candidate_restricted_forward_kl


class OnlineUBTreeModel(OnlineDFlashModel):
    """Joint forward KL on top-256 support plus full-vocabulary proposer CE.

    The frozen target's row j predicts token j+1. The draft row j predicts the
    token at j, so the teacher gather is shifted by exactly one position.
    """

    def __init__(self, *, kl_temperature=1.0, proposer_ce_weight=0.1, **kwargs):
        super().__init__(**kwargs)
        if not math.isfinite(kl_temperature) or kl_temperature < 0:
            raise ValueError("kl_temperature must be finite and nonnegative")
        if not math.isfinite(proposer_ce_weight) or proposer_ce_weight < 0:
            raise ValueError("proposer_ce_weight must be finite and nonnegative")
        if self.loss_decay_gamma is not None:
            raise ValueError(
                "UBTree uses uniform position weights; set loss_decay_gamma=null"
            )
        self.kl_temperature = kl_temperature
        self.proposer_ce_weight = proposer_ce_weight
        metadata = self.draft_model.config.dflash_config["bigram_selector"]
        self.training_support_size = int(metadata.get("training_kl_support_k", 256))
        if not 1 <= self.training_support_size <= self.draft_model.config.vocab_size:
            raise ValueError("training_kl_support_k must be in [1, vocab_size]")
        self.lm_head.requires_grad_(False)
        self.embed_tokens.requires_grad_(False)

    def forward(
        self,
        input_ids,
        hidden_states,
        loss_mask,
        target_last_hidden_states,
        max_valid_anchors=None,
        collect_detailed_metrics=True,
    ):
        del collect_detailed_metrics
        if target_last_hidden_states.shape[:2] != input_ids.shape:
            raise ValueError("target final hidden states must align with input_ids")
        anchors, keep, hidden = self._forward_draft_blocks(
            input_ids=input_ids,
            hidden_states=hidden_states,
            loss_mask=loss_mask,
            max_valid_anchors=max_valid_anchors,
        )
        batch, length = input_ids.shape
        blocks = anchors.shape[1]
        hidden = hidden.reshape(batch, blocks, self.block_size, -1)[:, :, 1:]
        offsets = torch.arange(1, self.block_size, device=input_ids.device)
        indices = anchors[..., None] + offsets
        safe = indices.clamp(max=length - 1)

        def gather(sequence, index):
            return sequence.gather(1, index.reshape(batch, -1)).reshape_as(index)

        labels = gather(input_ids, safe)
        predecessors = gather(input_ids, (indices - 1).clamp(max=length - 1))
        valid = keep[..., None] & (indices < length) & (gather(loss_mask, safe) > 0)
        teacher_indices = (indices - 1).clamp(max=length - 1)
        teacher = target_last_hidden_states.gather(
            1,
            teacher_indices.reshape(batch, -1, 1).expand(
                -1, -1, target_last_hidden_states.shape[-1]
            ),
        )
        teacher = teacher.reshape(batch, blocks, self.block_size - 1, -1)
        # Recompute vocabulary projections on backward, bounding peak logits by
        # objective_chunk_blocks rather than num_anchors * sequence vocabulary.
        numerator, denominator, kl_num, ce_num, correct = checkpointed_chunk_reduce(
            self._chunk,
            hidden,
            labels,
            predecessors,
            valid,
            teacher,
            chunk_size=self.objective_chunk_blocks,
            dim=1,
        )
        loss = numerator / denominator.clamp_min(1)
        accuracy = correct / denominator.clamp_min(1)
        return (
            loss,
            accuracy,
            {
                "accuracy_denom": denominator.detach(),
                "loss_terms": (numerator, denominator.detach()),
                "ratio_metrics": {
                    "ubtree/kl": (kl_num.detach(), denominator.detach()),
                    "ubtree/proposer_ce": (ce_num.detach(), denominator.detach()),
                    "ubtree/accuracy": (correct.detach(), denominator.detach()),
                },
            },
        )

    def _chunk(self, hidden, labels, predecessors, valid, teacher):
        unary = self.lm_head(hidden).float()
        logits, candidates = unary.topk(self.training_support_size, dim=-1)
        scores = self.draft_model.bigram_selector.score_candidates(
            hidden,
            predecessors,
            candidates,
            unary_candidate_logits=logits,
            target_embedding_weight=self.embed_tokens.weight,
        )
        with torch.no_grad():
            # A full teacher projection avoids allocating [B,N,D,K,H] selected
            # head weights (many GiB even with small K). Chunking bounds this.
            teacher_logits = self.lm_head(teacher).float().gather(-1, candidates)
        kl = candidate_restricted_forward_kl(
            teacher_logits, scores, self.kl_temperature
        )
        ce = F.cross_entropy(
            unary.flatten(0, -2), labels.flatten(), reduction="none"
        ).reshape_as(labels)
        weight = valid.float()
        kl_num = (kl * weight).sum()
        ce_num = (ce * weight).sum()
        selected = candidates.gather(-1, scores.argmax(-1, keepdim=True)).squeeze(-1)
        correct = ((selected == labels) & valid).float().sum()
        return (
            kl_num + self.proposer_ce_weight * ce_num,
            weight.sum(),
            kl_num,
            ce_num,
            correct,
        )
