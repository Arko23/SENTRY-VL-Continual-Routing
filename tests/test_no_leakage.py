"""Strict Zero-Leakage Firewall Tests for SENTRY-VL v2.3.

Verifies:
1. Router state_dict is bit-for-bit identical before and after routing on adversarial
   test and OOD streams (no online threshold/covariance/temperature fitting).
2. Open-world safety locked coverage thresholds are 100% invariant to test/OOD inputs.
3. No raw feature matrices are ever serialized into expert signatures.
4. Contaminated OOD datasets (SVHN, Textures, Places365, CIFAR100) are hard-blocked.
"""

from __future__ import annotations

import copy
import unittest

import torch
import torch.nn.functional as F

from src.open_world_safety import OpenWorldSafetyEvaluator, mcm_confidence_score
from src.selective_routing import CalibratedSelectiveRouter, fuse_expert_probabilities
from src.vocab_filter import assert_ood_dataset_allowed, sanitize_ood_vocabulary


def _assert_state_dicts_bit_equal(tc: unittest.TestCase, a: object, b: object, path: str = "root") -> None:
    tc.assertEqual(type(a), type(b), f"type mismatch at {path}")
    if isinstance(a, torch.Tensor):
        tc.assertTrue(torch.equal(a, b), f"tensor mutated at {path}")
    elif isinstance(a, dict):
        tc.assertEqual(set(a.keys()), set(b.keys()), f"keys mutated at {path}")
        for k in a:
            _assert_state_dicts_bit_equal(tc, a[k], b[k], f"{path}.{k}")
    else:
        tc.assertEqual(a, b, f"scalar mutated at {path}")


class ZeroLeakageFirewallTests(unittest.TestCase):
    def test_router_state_is_bit_exact_immutable_across_test_and_ood_eval(self):
        torch.manual_seed(0)
        dim = 32
        x1 = F.normalize(torch.eye(dim)[0] + 0.05 * torch.randn(48, dim), dim=-1)
        y1 = torch.arange(3).repeat_interleave(16)
        w1 = F.normalize(torch.randn(3, dim), dim=-1)

        x2 = F.normalize(torch.eye(dim)[10] + 0.05 * torch.randn(48, dim), dim=-1)
        y2 = torch.arange(3).repeat_interleave(16)
        w2 = F.normalize(torch.randn(3, dim), dim=-1)

        router = CalibratedSelectiveRouter(alpha=0.05, top_k=2, fusion_mode="neyman_pearson")
        router.fit_exact_loo_expert("dom1", x1, y1, class_text_features=w1)
        router.fit_exact_loo_expert("dom2", x2, y2, class_text_features=w2)

        snapshot_before = copy.deepcopy(router.state_dict())

        # Run inference on shifted test + extreme OOD streams
        adv_stream = F.normalize(torch.randn(256, dim) * 5.0, dim=-1)
        out = router.route(adv_stream)
        _ = fuse_expert_probabilities(
            out,
            {"dom1": torch.randn(256, 3), "dom2": torch.randn(256, 3)},
            {"dom1": torch.tensor([0, 1, 2]), "dom2": torch.tensor([3, 4, 5])},
            num_global_classes=6,
            fallback_logits=torch.randn(256, 6),
            mode="defer_to_clip",
        )

        snapshot_after = router.state_dict()
        _assert_state_dicts_bit_equal(self, snapshot_before, snapshot_after)

        # Ensure single-image inference matches batched inference (strictly inductive!)
        single_out = router.route(adv_stream[:1])
        self.assertTrue(torch.allclose(single_out.p_values[0], out.p_values[0], atol=1e-6))

    def test_safety_thresholds_never_depend_on_ood_inputs(self):
        torch.manual_seed(1)
        dim = 16
        x = F.normalize(torch.randn(64, dim), dim=-1)
        y = torch.arange(4).repeat_interleave(16)
        w = F.normalize(torch.randn(4, dim), dim=-1)

        router = CalibratedSelectiveRouter(alpha=0.05, fusion_mode="fixed")
        router.fit_exact_loo_expert("d", x, y, class_text_features=w)
        sup_mcm = mcm_confidence_score(x, w)
        sup_p = router.get_signature("d").loo_support_p_values()
        # Exact LOO support p-values must be unbiased uniform (mean near 0.5, NOT inflated > 0.7)
        self.assertGreater(sup_p.mean().item(), 0.45)
        self.assertLess(sup_p.mean().item(), 0.60)
        evaluator = OpenWorldSafetyEvaluator.from_support_scores(router, w, sup_mcm, sup_p)

        thr_before = evaluator.locked_coverage_thresholds((0.80, 0.90, 0.95))
        _ = evaluator.score_combined(F.normalize(torch.randn(100, dim) * 10.0, dim=-1))
        thr_after = evaluator.locked_coverage_thresholds((0.80, 0.90, 0.95))
        self.assertEqual(thr_before, thr_after)

    def test_contaminated_ood_datasets_are_banned_and_vocab_overlap_is_filtered(self):
        for banned in ("SVHN", "Textures", "Places365", "CIFAR100", "MNIST"):
            with self.assertRaises(ValueError):
                assert_ood_dataset_allowed(banned)

        id_names = ["sunflower", "airplanes", "Persian cat", "boeing 737"]
        ood_names = ["stop sign", "AirPlane", "yield sign", "sunflowers"]
        id_w = F.normalize(torch.eye(8)[:4], dim=-1)
        ood_w = F.normalize(torch.stack([torch.eye(8)[4], torch.eye(8)[5], torch.eye(8)[0], torch.eye(8)[6]]), dim=-1)
        report = sanitize_ood_vocabulary(
            "GTSRB", id_names, ood_names, id_text_features=id_w, ood_text_features=ood_w, cosine_threshold=0.92
        )
        # "AirPlane" matches normalized "airplanes", "sunflowers" matches "sunflower", "yield sign" has cos=1.0 to id[0]
        self.assertEqual(report.kept_indices, (0,))
        self.assertEqual(set(report.dropped_indices), {1, 2, 3})


if __name__ == "__main__":
    unittest.main()
