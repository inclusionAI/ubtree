"""On-demand target capture: CPU contracts plus an opt-in native GPU smoke."""

import json
import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM, Qwen3Model

from specforge.inference.adapters.transformers_capture import TransformersDFlashCapture
from specforge.training.colocated import OnDemandFeatureStore


def target_config():
    return Qwen3Config(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
        vocab_size=32,
        max_position_embeddings=128,
        layer_types=["full_attention"] * 3,
    )


def payload():
    return {
        "input_ids": [2, 3, 4, 5, 6, 7, 8, 9],
        "loss_mask": [0, 0, 1, 1, 1, 1, 1, 1],
    }


class TransformersCaptureTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        torch.set_num_threads(1)
        self.target = Qwen3Model(target_config())

    def test_selected_layers_match_hf_and_allow_draft_backward(self):
        capture = TransformersDFlashCapture(self.target, [0, 2])
        # Transformers may own persistent output-capture hooks; our adapter
        # must preserve them, not require the model to have no hooks at all.
        hooks_before = [dict(layer._forward_hooks) for layer in self.target.layers]
        features = capture(payload())
        self.assertEqual(
            [dict(layer._forward_hooks) for layer in self.target.layers], hooks_before
        )
        with torch.no_grad():
            expected = self.target(
                features["input_ids"], output_hidden_states=True, use_cache=False
            )
        torch.testing.assert_close(
            features["hidden_states"],
            torch.cat([expected.hidden_states[1], expected.hidden_states[3]], -1),
        )
        torch.testing.assert_close(
            features["target_last_hidden_states"], expected.last_hidden_state
        )
        self.assertFalse(self.target.training)
        self.assertTrue(all(not p.requires_grad for p in self.target.parameters()))
        self.assertTrue(
            all(not t.requires_grad and not t.is_inference() for t in features.values())
        )
        draft = torch.nn.Linear(32, 1)
        draft(features["hidden_states"]).sum().backward()
        self.assertIsNotNone(draft.weight.grad)
        self.assertTrue(all(p.grad is None for p in self.target.parameters()))

    def test_capture_never_requests_logits_or_cache_and_cleans_failed_hooks(self):
        capture = TransformersDFlashCapture(self.target, [0, 1])
        with patch.object(self.target, "forward", wraps=self.target.forward) as forward:
            capture(payload())
        self.assertFalse(forward.call_args.kwargs["use_cache"])
        self.assertFalse(forward.call_args.kwargs["output_hidden_states"])
        with patch.object(
            self.target, "forward", side_effect=RuntimeError("failed target")
        ):
            with self.assertRaisesRegex(RuntimeError, "failed target"):
                capture(payload())
        self.assertTrue(all(not layer._forward_hooks for layer in self.target.layers))
        for layers in ([], [True], [0, 0], [-1], [3]):
            with self.assertRaises(ValueError):
                TransformersDFlashCapture(self.target, layers)
        with self.assertRaises(ValueError):
            capture({"input_ids": [1], "loss_mask": []})

    def test_pretrained_backbone_loading_preserves_rng(self):
        from specforge.config import Config

        with tempfile.TemporaryDirectory() as directory:
            Qwen3ForCausalLM(target_config()).save_pretrained(directory)
            cfg = Config.model_validate(
                {
                    "model": {
                        "target_model_path": directory,
                        "draft_model_config": "draft.json",
                        "target_backend": "transformers",
                        "torch_dtype": "float32",
                    },
                    "data": {"train_data_path": "tokens.jsonl"},
                    "training": {"strategy": "ubtree"},
                }
            )
            before = torch.get_rng_state()
            with patch(
                "specforge.utils.get_local_device", return_value=torch.device("cpu")
            ):
                capture = TransformersDFlashCapture.from_pretrained(cfg, [0, 2])
            self.assertTrue(torch.equal(before, torch.get_rng_state()))
            self.assertIsInstance(capture.target, Qwen3Model)
            self.assertFalse(hasattr(capture.target, "lm_head"))
            self.assertEqual(capture(payload())["hidden_states"].shape, (1, 8, 32))
            capture.close()
            self.assertIsNone(capture.target)

    def test_store_recomputes_tokens_without_resident_features(self):
        from specforge.runtime.contracts import assert_no_tensors

        capture = TransformersDFlashCapture(self.target, [0])
        store = OnDemandFeatureStore(
            [{"payload": payload()}],
            capture,
            run_id="test",
            strategy="ubtree",
            required_features={"hidden_states"},
        )
        ref = store.ref(0)
        assert_no_tensors(ref)
        first, handle = store.get(ref)
        second, handle2 = store.get(ref)
        self.assertNotEqual(handle.generation, handle2.generation)
        self.assertNotEqual(
            first["hidden_states"].data_ptr(), second["hidden_states"].data_ptr()
        )
        torch.testing.assert_close(first["hidden_states"], second["hidden_states"])
        store.release(handle)
        store.release(handle)  # stale release is harmless
        self.assertEqual(store.health()["resident_bytes"], 0)
        with self.assertRaisesRegex(ValueError, "another online run"):
            store.get(replace(ref, run_id="other"))
        with self.assertRaisesRegex(ValueError, "outside"):
            store.get(store.ref(-1))
        selected, _ = store.get(ref, names=["hidden_states"], device="cpu")
        self.assertEqual(set(selected), {"hidden_states"})
        store.close()

    def test_native_builder_preserves_resume_and_epoch_contracts(self):
        from specforge.algorithms.builtin import builtin_algorithm_registry
        from specforge.config import Config
        from specforge.training.colocated import build_transformers_training_run

        cfg = Config.model_validate(
            {
                "model": {
                    "target_model_path": "target",
                    "draft_model_config": "draft.json",
                    "target_backend": "transformers",
                },
                "data": {"train_data_path": "tokens.jsonl", "cache_dir": "/tmp/cache"},
                "training": {"strategy": "ubtree"},
            }
        )
        algorithm = builtin_algorithm_registry().resolve("ubtree")
        capture = TransformersDFlashCapture(self.target, [0])
        provider = replace(
            algorithm.providers.transformers[0], build_capture=lambda *a: capture
        )
        algorithm = replace(
            algorithm, providers=replace(algorithm.providers, transformers=(provider,))
        )
        prompts = [{"payload": payload()} for _ in range(12)]
        seen = []

        def prepare(prompt_cfg):
            seen.append(prompt_cfg.data.cache_dir)
            return prompts

        with patch("specforge.launch._assemble_trainer") as assemble:
            build_transformers_training_run(
                cfg,
                algorithm,
                SimpleNamespace(model="draft", target_head=None, input_tools=None),
                prepare_prompts=prepare,
                launch_kwargs={"modality": "text"},
            )
        kw = assemble.call_args.kwargs
        self.assertEqual(seen, ["/tmp/cache/rank-0"])
        self.assertEqual(cfg.data.cache_dir, "/tmp/cache")
        self.assertEqual(kw["dataloader_num_workers"], 0)
        self.assertFalse(kw["durable_ack"])
        self.assertEqual(kw["checkpoint_extra"]["online_prompt_count"], 12)
        refs = kw["ref_source"]["refs_for_epoch"]
        self.assertEqual(refs(0), refs(0))
        self.assertNotEqual(refs(0), refs(1))
        self.assertEqual({ref.sample_id for ref in refs(1)}, set(map(str, range(12))))
        kw["on_fit_finally"]()
        self.assertIsNone(capture.target)


@unittest.skipUnless(
    os.environ.get("SPECFORGE_RUN_GPU_SMOKE") == "1" and torch.cuda.is_available(),
    "opt-in single-GPU native training smoke",
)
class TransformersNativeSmokeTest(unittest.TestCase):
    def setUp(self):
        from specforge.distributed import destroy_distributed

        # CLI failures abort groups for process exit. These tests intentionally
        # catch one failure, so destroy the aborted default group before the
        # next independent smoke reuses this Python interpreter.
        self.addCleanup(destroy_distributed)

    def test_ubtree_two_updates_checkpoint_resume_and_frozen_target(self):
        self._run_two_updates("ubtree")

    def test_dflash_two_updates_checkpoint_resume_and_frozen_target(self):
        self._run_two_updates("dflash")

    def _run_two_updates(self, strategy):
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from transformers import PreTrainedTokenizerFast

        from specforge.application import resolve_run
        from specforge.cli import _train
        from specforge.config import Config
        from tests.test_modeling.test_ubtree import tiny_config

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            target_path = root / "target"
            Qwen3ForCausalLM(target_config()).save_pretrained(target_path)
            vocab = {f"t{i}": i for i in range(32)}
            tokenizer = PreTrainedTokenizerFast(
                tokenizer_object=Tokenizer(WordLevel(vocab, unk_token="t0")),
                unk_token="t0",
                pad_token="t0",
                eos_token="t1",
            )
            tokenizer.save_pretrained(target_path)
            draft = tiny_config()
            if strategy == "dflash":
                draft.architectures = ["DFlashDraftModel"]
                draft.dflash_config.pop("bigram_selector")
            draft.num_target_layers = 3
            draft.to_json_file(root / "draft.json")
            # Exercise the actual pretokenized JSONL loader, not mocked features.
            (root / "tokens.jsonl").write_text(
                "\n".join(json.dumps(payload()) for _ in range(2))
            )
            cfg = Config.model_validate(
                {
                    "model": {
                        "target_model_path": str(target_path),
                        "draft_model_config": str(root / "draft.json"),
                        "target_backend": "transformers",
                        "torch_dtype": "bfloat16",
                    },
                    "data": {
                        "train_data_path": str(root / "tokens.jsonl"),
                        "cache_dir": str(root / "cache"),
                        "max_length": 16,
                        "dataloader_num_workers": 0,
                    },
                    "training": {
                        "strategy": strategy,
                        "num_epochs": 1,
                        "batch_size": 1,
                        "attention_backend": "sdpa",
                        "num_anchors": 2,
                        "objective_chunk_blocks": 1,
                        "save_interval": 0,
                        "log_interval": 1,
                        "warmup_ratio": 0,
                    },
                    "run_id": "smoke",
                    "output_dir": str(root / "output"),
                }
            )
            snapshots = []
            original = TransformersDFlashCapture.from_pretrained.__func__

            def record(cls, config, layers):
                capture = original(cls, config, layers)
                snapshots.append(
                    (
                        capture.target,
                        {
                            n: p.detach().clone()
                            for n, p in capture.target.named_parameters()
                        },
                    )
                )
                return capture

            with patch.object(
                TransformersDFlashCapture, "from_pretrained", classmethod(record)
            ):
                self.assertEqual(_train(resolve_run(cfg)), 2)
            for target, weights in snapshots:
                self.assertEqual(next(target.parameters()).device.type, "cuda")
                for name, param in target.named_parameters():
                    self.assertIsNone(param.grad)
                    torch.testing.assert_close(param, weights[name], rtol=0, atol=0)
            checkpoint = root / "output/smoke-latest"
            state = torch.load(
                checkpoint / "training_state.pt", map_location="cpu", weights_only=False
            )
            self.assertEqual(state["global_step"], 2)
            self.assertEqual(state["epoch"], 1)
            self.assertEqual(state["online_backend"], "transformers-qwen3-sdpa-v1")
            self.assertEqual(state["online_prompt_count"], 2)
            cfg.training.resume_from = str(checkpoint)
            self.assertEqual(_train(resolve_run(cfg)), 2)
            changed = payload()
            changed["input_ids"][2] = 15
            (root / "tokens.jsonl").write_text(
                "\n".join(json.dumps(changed) for _ in range(2))
            )
            with self.assertRaisesRegex(ValueError, "online_prompt_digest"):
                _train(resolve_run(cfg))


if __name__ == "__main__":
    unittest.main()
