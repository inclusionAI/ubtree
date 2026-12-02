import copy
import unittest
from unittest.mock import patch

import torch
from torch import nn
from transformers import Qwen3Config, Qwen3ForCausalLM

from specforge.algorithms.ubtree.model import OnlineUBTreeModel
from specforge.core.ubtree import candidate_restricted_forward_kl
from specforge.inference.ubtree.generate import autoregressive, generate
from specforge.inference.ubtree.tree import build_bigram_tree_cpu
from specforge.modeling.draft.ubtree import UBTreeDraftModel
from specforge.optimizer import BF16Optimizer


def tiny_config():
    return Qwen3Config(
        architectures=["UBTreeDraftModel"],
        hidden_size=16,
        intermediate_size=32,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
        num_hidden_layers=1,
        num_target_layers=2,
        vocab_size=32,
        max_position_embeddings=128,
        block_size=4,
        layer_types=["full_attention"],
        dflash_config={
            "mask_token_id": 31,
            "target_layer_ids": [0],
            "bigram_selector": {
                "architecture": "cp",
                "rank": 4,
                "candidate_k": 4,
                "training_kl_support_k": 8,
                "token_factorizer": "target_embedding_mlp",
                "factorizer_hidden_width": 8,
                "target_embedding_dim": 16,
                "adds_unary_logits": True,
                "depth_conditioning": "unary_correction_two_scale",
                "hidden_projection_type": "shared",
                "tree_budget": 8,
                "tree_supertree_width": 3,
                "tree_depth_bonus": 0.0,
            },
        },
    )


def training_model(chunk=0):
    return OnlineUBTreeModel(
        draft_model=UBTreeDraftModel(tiny_config()),
        target_lm_head=nn.Linear(16, 32, bias=False),
        target_embed_tokens=nn.Embedding(32, 16),
        mask_token_id=31,
        block_size=4,
        attention_backend="sdpa",
        num_anchors=4,
        objective_chunk_blocks=chunk,
    )


class UBTreeModelTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        torch.set_num_threads(1)

    def test_kl_teacher_only_temperature_and_ties(self):
        teacher = torch.tensor([[2.0, 2.0, 0.0]], requires_grad=True)
        student = torch.tensor([[1.0, 0.0, -1.0]], requires_grad=True)
        for temperature in (0.0, 0.5, 1.0, 2.0):
            actual = candidate_restricted_forward_kl(teacher, student, temperature)
            p = (
                torch.tensor([[0.5, 0.5, 0.0]])
                if temperature == 0
                else (teacher.detach() / temperature).softmax(-1)
            )
            expected = (p * (p.clamp_min(1e-30).log() - student.log_softmax(-1))).sum(
                -1
            )
            torch.testing.assert_close(actual, expected)
        actual.sum().backward()
        self.assertIsNone(teacher.grad)
        self.assertGreater(student.grad.abs().sum(), 0)
        for temperature in (-1.0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                candidate_restricted_forward_kl(teacher, student, temperature)

    def test_cp_formula_and_live_cache_parity(self):
        selector = UBTreeDraftModel(tiny_config()).bigram_selector
        embedding = nn.Embedding(32, 16).weight
        hidden = torch.randn(2, 3, 16)
        prev = torch.randint(32, (2, 3))
        candidates = torch.randint(32, (2, 3, 4))
        unary = torch.randn(2, 3, 4)
        live = selector.score_candidates(
            hidden,
            prev,
            candidates,
            unary_candidate_logits=unary,
            target_embedding_weight=embedding,
        )
        factorizer = selector.tied_token_factorizer
        expected = unary + torch.einsum(
            "...r,...r,...kr->...k",
            selector.hidden_projection(hidden),
            factorizer.predecessor_mlp(embedding[prev]),
            factorizer.successor_mlp(embedding[candidates]),
        )
        torch.testing.assert_close(live, expected)
        live.sum().backward()
        for name, param in selector.named_parameters():
            self.assertIsNotNone(param.grad, name)
            self.assertTrue(torch.isfinite(param.grad).all(), name)
        selector.eval()
        selector.materialize_factor_cache(embedding)
        cached = selector.score_candidates(
            hidden, prev, candidates, unary_candidate_logits=unary
        )
        torch.testing.assert_close(live, cached)
        self.assertFalse(any("cache" in key for key in selector.state_dict()))
        with torch.no_grad():
            embedding.add_(1)
        selector.materialize_factor_cache(embedding)
        refreshed = selector.score_candidates(
            hidden, prev, candidates, unary_candidate_logits=unary
        )
        self.assertFalse(torch.equal(cached, refreshed))

    def test_chunked_training_gradients(self):
        full = training_model(0)
        chunked = copy.deepcopy(full)
        chunked.objective_chunk_blocks = 1
        args = dict(
            input_ids=torch.randint(0, 31, (2, 10)),
            hidden_states=torch.randn(2, 10, 16),
            target_last_hidden_states=torch.randn(2, 10, 16),
            loss_mask=torch.ones(2, 10),
        )
        args["loss_mask"][1, 7:] = 0
        results = []
        for model in (full, chunked):
            torch.manual_seed(5)
            loss, _, metrics = model(**args)
            loss.backward()
            num, den = metrics["loss_terms"]
            torch.testing.assert_close(loss, num / den)
            self.assertIsNone(model.lm_head.weight.grad)
            self.assertIsNone(model.embed_tokens.weight.grad)
            results.append(loss)
        torch.testing.assert_close(*results)
        for (name, a), (_, b) in zip(
            full.named_parameters(), chunked.named_parameters()
        ):
            if a.requires_grad:
                self.assertIsNotNone(a.grad, name)
                torch.testing.assert_close(a.grad, b.grad, atol=1e-6, rtol=1e-4)

    def test_teacher_shift_and_mask(self):
        model = training_model()
        ids = torch.arange(6).unsqueeze(0)
        teacher = torch.arange(6.0).view(1, 6, 1).expand(-1, -1, 16)
        anchors = torch.tensor([[1, 4]])
        hidden = torch.randn(1, 8, 16, requires_grad=True)
        seen = {}

        def chunk(hidden, labels, predecessors, valid, teacher):
            seen.update(
                labels=labels, predecessors=predecessors, valid=valid, teacher=teacher
            )
            zero = hidden.sum() * 0
            return zero, valid.float().sum(), zero, zero, zero

        with (
            patch.object(
                model,
                "_forward_draft_blocks",
                return_value=(anchors, torch.ones(1, 2, dtype=torch.bool), hidden),
            ),
            patch.object(model, "_chunk", side_effect=chunk),
        ):
            model(ids, torch.zeros(1, 6, 16), torch.ones(1, 6), teacher)
        self.assertEqual(seen["teacher"][0, 0, :, 0].tolist(), [1, 2, 3])
        self.assertEqual(seen["labels"][0, 0].tolist(), [2, 3, 4])
        self.assertEqual(seen["predecessors"][0, 0].tolist(), [1, 2, 3])
        self.assertEqual(seen["valid"][0, 1].tolist(), [True, False, False])

    def test_greedy_matches_ar_and_tail(self):
        target_config = tiny_config()
        target_config.num_hidden_layers = 2
        target_config.layer_types = ["full_attention"] * 2
        target_config._attn_implementation = "sdpa"
        target = Qwen3ForCausalLM(target_config).eval()
        draft = UBTreeDraftModel(tiny_config()).eval()
        draft.config._attn_implementation = "sdpa"
        prompt = torch.tensor([[1, 2, 3]])
        for count in (0, 1, 2, 7, 17):
            actual = generate(
                draft, target, prompt, max_new_tokens=count, use_cuda_graph=False
            )
            expected = autoregressive(target, prompt, max_new_tokens=count)
            torch.testing.assert_close(actual.output_ids, expected.output_ids)
            self.assertEqual(actual.decode_tokens, max(0, count - 1))
            self.assertEqual(sum(actual.acceptance_lengths), actual.decode_tokens)
        eos = int(expected.output_ids[0, 3])
        result = generate(
            draft,
            target,
            prompt,
            max_new_tokens=17,
            stop_token_ids=[eos],
            use_cuda_graph=False,
        )
        self.assertEqual(result.output_ids.shape[1], 4)
        self.assertEqual(result.decode_tokens, 0)

    def test_learning_rate_groups_and_resume(self):
        model = nn.Sequential(nn.Linear(2, 2), nn.Linear(2, 1))
        options = dict(
            lr=2e-5,
            parameter_lrs={"1.weight": 6e-4, "1.bias": 6e-4},
            total_steps=10,
            warmup_ratio=0.2,
        )
        optimizer = BF16Optimizer(model, **options)
        model(torch.ones(1, 2)).sum().backward()
        optimizer.step()
        groups = optimizer.optimizer.param_groups
        self.assertAlmostEqual(groups[1]["lr"] / groups[0]["lr"], 30)
        clone = copy.deepcopy(model)
        resumed = BF16Optimizer(clone, **options)
        with patch("specforge.optimizer.print_on_rank0"):
            resumed.load_state_dict(copy.deepcopy(optimizer.state_dict()))
        for net, opt in ((model, optimizer), (clone, resumed)):
            net(torch.ones(1, 2)).sum().backward()
            opt.step()
        for a, b in zip(model.parameters(), clone.parameters()):
            torch.testing.assert_close(a, b)


if __name__ == "__main__":
    unittest.main()


@unittest.skipUnless(torch.cuda.is_available(), "CUDA graph validation requires a GPU")
class UBTreeCudaTest(unittest.TestCase):
    def test_unified_graph_matches_cpu_tree_and_ar(self):
        from specforge.inference.ubtree.fused import DFlashUnifiedSelectorTreeGraph

        torch.manual_seed(91)
        torch.set_num_threads(1)
        config = tiny_config()
        draft = UBTreeDraftModel(config).cuda().to(torch.bfloat16).eval()
        embedding = nn.Embedding(32, 16).cuda().to(torch.bfloat16)
        head = nn.Linear(16, 32, bias=False).cuda().to(torch.bfloat16)
        selector = draft.bigram_selector
        # Avoid BF16-rounded equal CP edges in this strict topology comparison;
        # CUDA topk and the CPU oracle intentionally use different tie ordering.
        selector.reset_parameters(0.3)
        selector.materialize_factor_cache(embedding.weight)
        graph = DFlashUnifiedSelectorTreeGraph(
            selector,
            head,
            device=torch.device("cuda"),
            positions=3,
            hidden_size=16,
            hidden_dtype=torch.bfloat16,
            candidate_k=4,
            budget=8,
            supertree_width=3,
            depth_bonus=0.0,
        )
        for _ in range(3):
            hidden = torch.randn(3, 16, device="cuda", dtype=torch.bfloat16)
            anchor = torch.tensor([1], device="cuda")
            candidates, unary, edges, actual = graph.run(hidden, anchor)
            expected = build_bigram_tree_cpu(
                anchor_token=anchor,
                candidate_ids=candidates,
                edge_log_probs=edges,
                budget=8,
                builder="pruned",
                supertree_width=3,
            )
            self.assertEqual(actual.parents, expected.parents)
            self.assertEqual(actual.token_values, expected.token_values)
            torch.testing.assert_close(actual.visibility.cpu(), expected.visibility_cpu)
        target_config = tiny_config()
        target_config._attn_implementation = "sdpa"
        target = Qwen3ForCausalLM(target_config).cuda().to(torch.bfloat16).eval()
        prompt = torch.tensor([[1, 2, 3]], device="cuda")
        actual = generate(draft, target, prompt, max_new_tokens=19, use_cuda_graph=True)
        expected = autoregressive(target, prompt, max_new_tokens=19)
        torch.testing.assert_close(actual.output_ids, expected.output_ids)
        self.assertEqual(sum(actual.acceptance_lengths), 18)
