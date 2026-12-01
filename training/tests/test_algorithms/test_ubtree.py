import unittest
from pathlib import Path

from specforge.algorithms.builtin import builtin_algorithm_registry
from specforge.algorithms.contracts import FeatureMode
from specforge.algorithms.ubtree.providers import parameter_lrs
from specforge.config import load_config


class UBTreeProviderTest(unittest.TestCase):
    def test_capture_includes_last_hidden_for_kl(self):
        registration = builtin_algorithm_registry().resolve("ubtree")
        for contract in registration.spec.feature_contracts:
            self.assertIn("target_last_hidden_states", contract.required_tensors)
        self.assertFalse(registration.providers.offline)
        self.assertEqual(registration.spec.feature_modes, {FeatureMode.STREAMING})
        with self.assertRaisesRegex(KeyError, "does not support"):
            registration.spec.feature_contract(FeatureMode.OFFLINE, "text")
        streaming = registration.providers.server_streaming[0]
        self.assertEqual(streaming.capture_method, "dflash")
        self.assertEqual(
            streaming.layout.last_hidden_feature, "target_last_hidden_states"
        )
        self.assertIs(registration.providers.step.parameter_lrs, parameter_lrs)
        for name in ("dflash", "dspark", "domino", "eagle3"):
            hook = (
                builtin_algorithm_registry().resolve(name).providers.step.parameter_lrs
            )
            self.assertIsNone(hook(None, None))

    def test_paper_recipes_load_and_keep_global_batch_32(self):
        root = Path(__file__).resolve().parents[2]
        paths = list(
            (root / "examples/configs/online/colocated").glob("*ubtree-*.yaml")
        )
        self.assertEqual(len(paths), 3)
        for path in paths:
            with self.subTest(path=path.name):
                config = load_config(str(path))
                self.assertEqual(config.mode, "online")
                self.assertEqual(config.training.num_epochs, 2)
                self.assertEqual(config.training.strategy, "ubtree")
                self.assertEqual(config.training.ubtree_kl_temperature, 1.0)
                self.assertEqual(
                    config.training.batch_size
                    * config.training.accumulation_steps
                    * config.deployment.trainer.nproc_per_node
                    * config.deployment.trainer.nnodes,
                    32,
                )
                self.assertTrue(config.model.draft_checkpoint_path)


if __name__ == "__main__":
    unittest.main()
