"""UBTree's step adapter for the shared optimizer-window reduction."""

from __future__ import annotations

from specforge.training.strategies.base import (
    DFlashTrainStrategy,
    StepOutput,
    _cpu_max_valid_anchors,
)


class UBTreeTrainStrategy(DFlashTrainStrategy):
    name = "ubtree"
    required_features = {
        "input_ids",
        "hidden_states",
        "loss_mask",
        "target_last_hidden_states",
    }

    def forward_loss(self, batch, ctx=None):
        self.validate_batch(batch)
        device = self._device()
        inputs = {
            name: batch.tensors[name].to(device, non_blocking=True)
            for name in self.required_features
        }
        inputs["max_valid_anchors"] = _cpu_max_valid_anchors(batch.tensors["loss_mask"])
        inputs["collect_detailed_metrics"] = (
            ctx.collect_detailed_metrics if ctx else True
        )
        loss, accuracy, metrics = self.dflash_model(**inputs)
        return StepOutput(
            loss=loss,
            metrics={"accuracy": accuracy.detach()},
            ratio_metrics=metrics["ratio_metrics"],
            loss_terms=metrics["loss_terms"],
        )
