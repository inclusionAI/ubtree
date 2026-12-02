"""Default provider hooks shared by built-in registrations."""

from __future__ import annotations


def empty_options(_config):
    return {}


def default_parameter_lrs(_config, _module):
    """Use the configured base learning rate for every trainable parameter."""
    return None


def empty_resume_contract(_config, _draft_model, _training_model):
    return {}


def no_missing_checkpoint_keys(_config, _draft_model, _training_model):
    return frozenset()


def one_loss_token(_config, _draft_config=None):
    return 1


def online_needs_input_tools(config, _draft_model):
    return config.mode == "online"


__all__ = [
    "build_transformers_dflash_capture",
    "empty_options",
    "default_parameter_lrs",
    "empty_resume_contract",
    "no_missing_checkpoint_keys",
    "one_loss_token",
    "online_needs_input_tools",
]


def build_transformers_dflash_capture(config, bundle):
    """Lazy target factory shared by the DFlash and UBTree providers."""
    from specforge.inference.adapters.transformers_capture import (
        TransformersDFlashCapture,
    )

    return TransformersDFlashCapture.from_pretrained(config, bundle.capture_layers)
