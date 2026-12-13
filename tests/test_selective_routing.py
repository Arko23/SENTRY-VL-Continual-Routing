import unittest

import torch
import torch.nn.functional as F

from src.selective_routing import (
    CalibratedSelectiveRouter,
    ExpertSignature,
    _exact_loo_view1,
    _fit_class_prototypes,
    _fit_clip_ridge,
    crossfit_expert_signature,
    fuse_expert_probabilities,
    split_support_for_calibration,
)


class SupportSplitTests(unittest.TestCase):
    def test_split_is_reproducible_disjoint_and_class_balanced(self):
        labels = torch.tensor([0] * 8 + [1] * 8)
        first = split_support_for_calibration(labels, calibration_per_class=3, seed=7)
        second = split_support_for_calibration(labels, calibration_per_class=3, seed=7)

        self.assertTrue(torch.equal(first.fit_indices, second.fit_indices))
        self.assertTrue(torch.equal(first.calibration_indices, second.calibration_indices))
        self.assertEqual(
            set(first.fit_indices.tolist()) & set(first.calibration_indices.tolist()), set()
        )
        self.assertEqual(len(first.fit_indices) + len(first.calibration_indices), len(labels))
        self.assertEqual((labels[first.calibration_indices] == 0).sum().item(), 3)
        self.assertEqual((labels[first.calibration_indices] == 1).sum().item(), 3)

    def test_split_refuses_to_remove_an_entire_class(self):
        with self.assertRaisesRegex(ValueError, "class 0 has 3 examples"):
            split_support_for_calibration(
                torch.tensor([0, 0, 0, 1, 1, 1, 1]), calibration_per_class=3
            )


class SelectiveRouterTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)
        self.router = CalibratedSelectiveRouter(alpha=0.10, top_k=1)
        self.router.fit_expert(
            "left",
            torch.randn(80, 2) * 0.02 + torch.tensor([-1.0, 0.0]),
            torch.randn(20, 2) * 0.02 + torch.tensor([-1.0, 0.0]),
        )
        self.router.fit_expert(
            "right",
            torch.randn(80, 2) * 0.02 + torch.tensor([1.0, 0.0]),
            torch.randn(20, 2) * 0.02 + torch.tensor([1.0, 0.0]),
        )

    def test_route_selects_matching_expert_and_abstains_on_far_feature(self):
        features = torch.tensor([[-1.0, 0.01], [1.0, -0.01], [0.0, 5.0]])
        output = self.router.route(features)

        self.assertTrue(output.accepted[:2].all())
        self.assertEqual(output.selected_expert[:2].tolist(), [0, 1])
        self.assertFalse(output.accepted[2].item())
        self.assertEqual(output.selected_expert[2].item(), -1)
        self.assertTrue(torch.allclose(output.weights[:2].sum(dim=1), torch.ones(2)))
        self.assertTrue(torch.equal(output.weights[2], torch.zeros(2)))

    def test_top_k_never_revives_rejected_expert(self):
        output = self.router.route(torch.tensor([[0.0, 5.0]]))
        self.assertFalse(output.candidate_mask.any().item())
        self.assertFalse(output.accepted.item())

    def test_logits_cannot_revive_a_rejected_expert(self):
        output = self.router.route(
            torch.tensor([[0.0, 5.0]]),
            expert_logits={
                "left": torch.tensor([[100.0, -100.0]]),
                "right": torch.tensor([[100.0, -100.0]]),
            },
        )
        self.assertFalse(output.accepted.item())
        self.assertEqual(output.selected_expert.item(), -1)

    def test_router_rejects_insufficient_calibration_for_its_risk_level(self):
        router = CalibratedSelectiveRouter(alpha=0.10)
        signature = ExpertSignature.fit("tiny", torch.randn(6, 4), torch.randn(3, 4))
        with self.assertRaisesRegex(ValueError, "requires at least 9"):
            router.add_signature(signature)

    def test_state_round_trip_preserves_routing(self):
        features = torch.tensor([[-1.0, 0.01], [1.0, -0.01]])
        restored = CalibratedSelectiveRouter.from_state_dict(self.router.state_dict())
        original = self.router.route(features)
        reloaded = restored.route(features)
        self.assertTrue(torch.equal(original.selected_expert, reloaded.selected_expert))
        self.assertTrue(torch.equal(original.candidate_mask, reloaded.candidate_mask))

    def test_fusion_respects_global_ids_and_abstention(self):
        features = torch.tensor([[-1.0, 0.0], [0.0, 5.0]])
        routing = self.router.route(features)
        logits = {
            "left": torch.tensor([[5.0, 0.0], [5.0, 0.0]]),
            "right": torch.tensor([[0.0, 5.0], [0.0, 5.0]]),
        }
        fused = fuse_expert_probabilities(
            routing,
            logits,
            {"left": torch.tensor([0, 1]), "right": torch.tensor([2, 3])},
            num_global_classes=4,
        )
        self.assertEqual(fused.predicted_class.tolist(), [0, -1])
        self.assertFalse(fused.unknown[0].item())
        self.assertTrue(fused.unknown[1].item())
        self.assertAlmostEqual(fused.class_probabilities[0].sum().item(), 1.0, places=6)
        self.assertEqual(fused.class_probabilities[1].sum().item(), 0.0)

    def test_signature_does_not_store_support_feature_matrix(self):
        signature = ExpertSignature.fit(
            "tiny",
            torch.randn(6, 4),
            torch.randn(3, 4),
            fit_labels=torch.tensor([3, 3, 3, 9, 9, 9]),
        )
        state = signature.state_dict()
        self.assertNotIn("fit_features", state)
        self.assertNotIn("calibration_features", state)
        self.assertEqual(state["centroid"].shape, torch.Size([4]))
        self.assertEqual(state["class_centroids"].shape, torch.Size([2, 4]))
        self.assertEqual(state["class_ids"].tolist(), [3, 9])

    def test_class_conditional_signature_accepts_each_observed_mode(self):
        router = CalibratedSelectiveRouter(alpha=0.10)
        fit = torch.cat(
            [
                torch.randn(30, 2) * 0.02 + torch.tensor([-1.0, 0.0]),
                torch.randn(30, 2) * 0.02 + torch.tensor([1.0, 0.0]),
            ]
        )
        calibration = torch.cat(
            [
                torch.randn(10, 2) * 0.02 + torch.tensor([-1.0, 0.0]),
                torch.randn(10, 2) * 0.02 + torch.tensor([1.0, 0.0]),
            ]
        )
        router.fit_expert("bimodal", fit, calibration, fit_labels=torch.tensor([0] * 30 + [1] * 30))
        output = router.route(torch.tensor([[-1.0, 0.01], [1.0, -0.01]]))
        self.assertTrue(output.accepted.all())

    def test_crossfit_calibration_keeps_all_support_examples_for_final_signature(self):
        features = torch.cat(
            [
                torch.randn(16, 3) * 0.02 + torch.tensor([-1.0, 0.0, 0.0]),
                torch.randn(16, 3) * 0.02 + torch.tensor([1.0, 0.0, 0.0]),
            ]
        )
        labels = torch.tensor([0] * 16 + [1] * 16)
        signature = crossfit_expert_signature("two-class", features, labels, num_folds=4, seed=5)
        self.assertEqual(signature.num_fit_examples, 32)
        self.assertEqual(signature.calibration_nonconformity.numel(), 32)
        self.assertEqual(signature.metadata["calibration_protocol"], "crossfit")


class ExactLOOAndDeferralV23Tests(unittest.TestCase):
    def test_exact_inv_wishart_loo_matches_brute_force_to_1e5(self):
        torch.manual_seed(123)
        n_cls, shots, dim = 4, 6, 16
        x = F.normalize(torch.randn(n_cls * shots, dim), dim=-1)
        y = torch.arange(n_cls).repeat_interleave(shots)

        x64 = x.double()
        _, mu, assign, counts = _fit_class_prototypes(x64, y)
        res = x64 - mu[assign]
        fast = _exact_loo_view1(
            x64, mu, assign, counts, res,
            covariance_mode="inv_wishart_full", kappa=0.5, kappa_df=10.0, variance_floor=1e-4, low_rank=8
        )
        brute = []
        for i in range(len(x)):
            mask = torch.ones(len(x), dtype=torch.bool)
            mask[i] = False
            sig_i = ExpertSignature.fit(
                "bf", x[mask], x[i : i + 1], fit_labels=y[mask],
                covariance_mode="inv_wishart_full", kappa=0.5, kappa_df=10.0, use_view2=False
            )
            brute.append(sig_i.view1_nonconformity(x[i : i + 1]).item())
        err = (fast - torch.tensor(brute, dtype=torch.float64)).abs().max().item()
        self.assertLess(err, 1e-5)

    def test_exact_ridge_hat_loo_matches_brute_force_to_1e5(self):
        torch.manual_seed(456)
        n_cls, shots, dim = 4, 6, 16
        x = F.normalize(torch.randn(n_cls * shots, dim), dim=-1)
        y = torch.arange(n_cls).repeat_interleave(shots)
        w_text = F.normalize(torch.randn(n_cls, dim), dim=-1)

        x64 = x.double()
        _, _, assign, _ = _fit_class_prototypes(x64, y)
        _, fast = _fit_clip_ridge(x64, assign, n_cls, w_text.double(), ridge_lambda=10.0, logit_scale=25.0)
        brute = []
        for i in range(len(x)):
            mask = torch.ones(len(x), dtype=torch.bool)
            mask[i] = False
            sig_i = ExpertSignature.fit(
                "bf", x[mask], x[i : i + 1], fit_labels=y[mask],
                covariance_mode="diagonal", class_text_features=w_text, use_view2=True, ridge_lambda=10.0
            )
            brute.append(sig_i.view2_nonconformity(x[i : i + 1]).item())
        err = (fast - torch.tensor(brute, dtype=torch.float64)).abs().max().item()
        self.assertLess(err, 1e-5)

    def test_defer_to_clip_mode_never_emits_minus_one_on_unseen_domain(self):
        torch.manual_seed(7)
        dim = 16
        base_a = torch.zeros(dim)
        base_a[0] = 1.0
        x_a = F.normalize(base_a + 0.03 * torch.randn(48, dim), dim=-1)
        y_a = torch.tensor([0] * 24 + [1] * 24)
        w_a = F.normalize(torch.stack([base_a, base_a + 0.05 * torch.eye(dim)[1]]), dim=-1)

        router = CalibratedSelectiveRouter(alpha=0.05, top_k=2, fusion_mode="fixed")
        router.fit_exact_loo_expert("task_a", x_a, y_a, class_text_features=w_a)

        unseen = torch.zeros(1, dim)
        unseen[0, 5] = 1.0
        query = torch.cat([x_a[:1], unseen], dim=0)
        routing = router.route(query)
        self.assertTrue(routing.accepted[0].item())
        self.assertFalse(routing.accepted[1].item())

        fallback_clip = torch.tensor([[0.1, 0.1, 0.0, 0.0], [0.0, 0.0, 0.1, 8.0]])
        fused = fuse_expert_probabilities(
            routing,
            {"task_a": torch.tensor([[6.0, 0.0], [6.0, 0.0]])},
            {"task_a": torch.tensor([0, 1])},
            num_global_classes=4,
            fallback_logits=fallback_clip,
            mode="defer_to_clip",
            deferral_mode="boundary_smooth",
        )
        self.assertEqual(fused.predicted_class.tolist(), [0, 3])
        self.assertFalse(fused.unknown.any().item())
        self.assertEqual(fused.deferred_to_clip.tolist(), [False, True])
        self.assertTrue(torch.allclose(fused.class_probabilities.sum(dim=1), torch.ones(2), atol=1e-5))

    def test_neyman_pearson_tuning_is_task_order_invariant_at_final_step(self):
        torch.manual_seed(99)
        dim = 16
        c0 = F.normalize(torch.eye(dim)[0] + 0.04 * torch.randn(32, dim), dim=-1)
        c1 = F.normalize(torch.eye(dim)[1] + 0.04 * torch.randn(32, dim), dim=-1)
        x_a = torch.cat([c0, c1], dim=0)
        y_a = torch.tensor([0] * 32 + [1] * 32)
        w_a = torch.eye(dim)[:2]

        c2 = F.normalize(torch.eye(dim)[4] + 0.04 * torch.randn(32, dim), dim=-1)
        c3 = F.normalize(torch.eye(dim)[5] + 0.04 * torch.randn(32, dim), dim=-1)
        x_b = torch.cat([c2, c3], dim=0)
        y_b = torch.tensor([0] * 32 + [1] * 32)
        w_b = torch.eye(dim)[4:6]

        r_ab = CalibratedSelectiveRouter(alpha=0.05, top_k=2, fusion_mode="neyman_pearson", seed=42)
        r_ab.fit_exact_loo_expert("A", x_a, y_a, class_text_features=w_a)
        r_ab.fit_exact_loo_expert("B", x_b, y_b, class_text_features=w_b)

        r_ba = CalibratedSelectiveRouter(alpha=0.05, top_k=2, fusion_mode="neyman_pearson", seed=42)
        r_ba.fit_exact_loo_expert("B", x_b, y_b, class_text_features=w_b)
        r_ba.fit_exact_loo_expert("A", x_a, y_a, class_text_features=w_a)

        self.assertEqual(r_ab.get_signature("A").beta, r_ba.get_signature("A").beta)
        self.assertEqual(r_ab.get_signature("B").beta, r_ba.get_signature("B").beta)

    def test_low_rank_mode_roundtrip_and_smaller_memory_than_full(self):
        torch.manual_seed(17)
        dim = 64
        x = F.normalize(torch.randn(64, dim), dim=-1)
        y = torch.arange(4).repeat_interleave(16)
        sig_full = ExpertSignature.fit_exact_loo("full", x, y, covariance_mode="inv_wishart_full")
        sig_lr = ExpertSignature.fit_exact_loo("lr", x, y, covariance_mode="low_rank", low_rank=8)
        self.assertLess(sig_lr.persistent_memory_bytes(fp16=True), sig_full.persistent_memory_bytes(fp16=True))
        restored = ExpertSignature.from_state_dict(sig_lr.state_dict())
        self.assertTrue(torch.allclose(sig_lr.conformal_p_value(x[:5]), restored.conformal_p_value(x[:5])))

        # Also verify fp16 serialized state_dict round-trips without NaN or large drift
        restored_fp16 = ExpertSignature.from_state_dict(sig_full.state_dict(fp16_matrices=True))
        p_orig = sig_full.conformal_p_value(x[:5])
        p_fp16 = restored_fp16.conformal_p_value(x[:5])
        self.assertTrue(torch.isfinite(p_fp16).all())
        self.assertLess((p_orig - p_fp16).abs().max().item(), 0.05)


if __name__ == "__main__":
    unittest.main()
