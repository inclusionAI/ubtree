"""Built-in UBTree registration and executable providers."""

from __future__ import annotations

from specforge.algorithms.common.defaults import (
    build_transformers_dflash_capture,
    empty_options,
    no_missing_checkpoint_keys,
)
from specforge.algorithms.common.hidden_states_data import build_dspark_collator
from specforge.algorithms.common.providers import (
    AlgorithmProviders,
    DraftConfigProvider,
    ModelProvider,
    ServerCaptureLayout,
    ServerStreamingProvider,
    StepProvider,
    TransformersFeatureProvider,
    make_registration,
)
from specforge.algorithms.contracts import (
    AlgorithmCapabilities,
    AlgorithmSpec,
    DraftRequirement,
    FeatureContract,
    FeatureMode,
)
from specforge.data.loss_mask import has_consecutive_supervised_tokens

ALGORITHM_NAME = "ubtree"
DRAFT_ARCHITECTURE = "UBTreeDraftModel"
COMPATIBLE_DRAFT_ARCHITECTURES = frozenset({DRAFT_ARCHITECTURE})


def build_step(wrapped_model, *, target_head=None, **_options):
    del target_head
    from specforge.algorithms.ubtree.strategy import UBTreeTrainStrategy

    return UBTreeTrainStrategy(wrapped_model)


def parameter_lrs(config, module):
    rates = {
        name: config.training.ubtree_selector_learning_rate
        for name, parameter in module.named_parameters()
        if parameter.requires_grad and "bigram_selector" in name.split(".")
    }
    if not rates:
        raise ValueError("UBTree optimizer found no selector parameters")
    return rates


def resume_contract(config, draft_model, training_model):
    """Reject resumes that change the support, objective or selector architecture."""
    return {
        "ubtree_selector": tuple(
            sorted(draft_model.config.dflash_config["bigram_selector"].items())
        ),
        "ubtree_block_size": training_model.block_size,
        "ubtree_target_layer_ids": tuple(draft_model.target_layer_ids),
        "ubtree_kl_temperature": training_model.kl_temperature,
        "ubtree_proposer_ce_weight": training_model.proposer_ce_weight,
        "ubtree_backbone_learning_rate": config.training.learning_rate,
        "ubtree_selector_learning_rate": config.training.ubtree_selector_learning_rate,
        "ubtree_num_anchors": training_model.num_anchors,
        "ubtree_mask_token_id": training_model.mask_token_id,
        "ubtree_attention_backend": training_model.attention_backend,
    }


def build_draft(config, draft_config):
    from specforge.algorithms.model_providers import build_registered_draft

    return build_registered_draft(config, draft_config)


def build_training_model(config, draft_model, draft_config, target_config, tokenizer):
    from specforge.algorithms.model_providers import _build_dflash_family_model
    from specforge.algorithms.ubtree.model import OnlineUBTreeModel

    return _build_dflash_family_model(
        config,
        draft_model,
        tokenizer,
        lambda common: OnlineUBTreeModel(
            **common,
            kl_temperature=config.training.ubtree_kl_temperature,
            proposer_ce_weight=config.training.ubtree_proposer_ce_weight,
        ),
    )


def resolve_capture_layers(config, draft_config, target_config):
    from specforge.algorithms.model_providers import resolve_dflash_capture_layers

    return resolve_dflash_capture_layers(config, draft_config, target_config)


def minimum_loss_tokens(config, draft_config):
    from specforge.algorithms.model_providers import dflash_min_loss_tokens

    return dflash_min_loss_tokens(config, draft_config)


def needs_input_tools(config, draft_model):
    from specforge.algorithms.model_providers import dflash_needs_input_tools

    return dflash_needs_input_tools(config, draft_model)


def algorithm_spec() -> AlgorithmSpec:
    ready = {
        "input_ids",
        "loss_mask",
        "hidden_states",
        "target_last_hidden_states",
    }
    return AlgorithmSpec(
        name=ALGORITHM_NAME,
        draft=DraftRequirement(
            compatible_architectures=COMPATIBLE_DRAFT_ARCHITECTURES,
            default_architecture=DRAFT_ARCHITECTURE,
        ),
        feature_contracts=(
            FeatureContract(
                mode=FeatureMode.STREAMING,
                modality="text",
                required_tensors=ready,
                allowed_target_representations={"hidden_state"},
                default_target_representation="hidden_state",
            ),
        ),
        capabilities=AlgorithmCapabilities(
            attention_backends={"eager", "sdpa", "flex_attention"},
        ),
    )


def algorithm_providers() -> AlgorithmProviders:
    return AlgorithmProviders(
        algorithm_name=ALGORITHM_NAME,
        step=StepProvider(
            build=build_step,
            options=empty_options,
            resume_contract=resume_contract,
            allowed_missing_checkpoint_keys=no_missing_checkpoint_keys,
            uses_external_target_head=False,
            parameter_lrs=parameter_lrs,
        ),
        model=ModelProvider(
            draft_config=DraftConfigProvider(
                architecture=DRAFT_ARCHITECTURE,
                compatible_architectures=COMPATIBLE_DRAFT_ARCHITECTURES,
                expected_auto_map_model="ubtree.UBTreeDraftModel",
            ),
            build_draft=build_draft,
            build_training_model=build_training_model,
            resolve_capture_layers=resolve_capture_layers,
            minimum_loss_tokens=minimum_loss_tokens,
            needs_input_tools=needs_input_tools,
            default_dataloader_num_workers=8,
            loss_mask_filter=has_consecutive_supervised_tokens,
        ),
        transformers=(
            TransformersFeatureProvider(
                modality="text",
                emitted_features=frozenset(
                    {
                        "input_ids",
                        "loss_mask",
                        "hidden_states",
                        "target_last_hidden_states",
                    }
                ),
                build_capture=build_transformers_dflash_capture,
                build_collator=build_dspark_collator,
            ),
        ),
        server_streaming=(
            ServerStreamingProvider(
                modality="text",
                capture_method="dflash",
                target_representation="hidden_state",
                layout=ServerCaptureLayout(
                    aux_feature="hidden_states",
                    last_hidden_feature="target_last_hidden_states",
                    passthrough=(
                        ("input_ids", "input_ids", ()),
                        ("loss_mask", "loss_mask", ()),
                    ),
                ),
                build_collator=build_dspark_collator,
            ),
        ),
    )


def create_registration():
    return make_registration(algorithm_spec(), algorithm_providers())


__all__ = ["algorithm_providers", "algorithm_spec", "create_registration"]
