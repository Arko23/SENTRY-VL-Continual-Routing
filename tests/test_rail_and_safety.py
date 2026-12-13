"""Unit tests for RAIL baseline, metrics, error decomposition, and dataset registry."""

from __future__ import annotations

import unittest

import numpy as np
import torch
import torch.nn.functional as F

from src.datasets_registry import build_union_vocabulary, sample_few_shot_indices, split_base_novel_classes
from src.metrics import (
    compute_gb2n_metrics,
    compute_xtail_metrics,
    decompose_routing_errors,
    paired_bootstrap_ci,
)
from src.open_world_safety import compute_ood_detection_metrics, compute_risk_coverage_curve
from src.rail_baseline import AnalyticRAILModel, RAILConfig


class RailAndMetricsTests(unittest.TestCase):
    def test_rail_chunked_woodbury_matches_direct_closed_form_ridge(self):
        torch.manual_seed(7)
        dim, num_cls = 16, 6
        x1 = F.normalize(torch.randn(40, dim), dim=-1)
        y1 = torch.randint(0, 3, (40,))
        x2 = F.normalize(torch.randn(40, dim), dim=-1)
        y2 = torch.randint(3, 6, (40,))

        cfg = RAILConfig(variant="primal", hidden_dim=64, ridge_gamma=5.0, seed=11)
        model = AnalyticRAILModel(dim, num_cls, cfg)
        model.update_task(x1, y1, chunk_size=13)
        model.update_task(x2, y2, chunk_size=17)

        # Direct closed-form solve on pooled expanded features
        h_all = torch.cat([model._expand(x1), model._expand(x2)], dim=0)
        y_all = F.one_hot(torch.cat([y1, y2], dim=0), num_classes=num_cls).double()
        direct_w = torch.linalg.solve(
            h_all.T @ h_all + cfg.ridge_gamma * torch.eye(cfg.hidden_dim, dtype=torch.float64),
            h_all.T @ y_all,
        )
        max_diff = (model.weight - direct_w).abs().max().item()
        self.assertLess(max_diff, 1e-6)

        w_text = F.normalize(torch.randn(num_cls, dim), dim=-1)
        probs = model.predict_probabilities(x1[:5], w_text)
        self.assertTrue(torch.allclose(probs.sum(dim=-1), torch.ones(5), atol=1e-5))

    def test_rail_seen_class_mask_preserves_unseen_transfer(self):
        # Task 0 = classes 0..2 (first 3 basis axes); Task 1 = classes 3..5 (unseen, axes 3..5)
        dim, num_cls = 12, 6
        w_text = torch.zeros(num_cls, dim)
        for c in range(num_cls):
            w_text[c, c] = 1.0
        torch.manual_seed(0)
        x_seen = F.normalize(w_text[torch.tensor([0, 1, 2] * 8)] + 0.05 * torch.randn(24, dim), dim=-1)
        y_seen = torch.tensor([0, 1, 2] * 8)
        x_unseen = F.normalize(w_text[torch.tensor([3, 4, 5] * 6)] + 0.05 * torch.randn(18, dim), dim=-1)
        y_unseen = torch.tensor([3, 4, 5] * 6)

        for variant in ("primal", "dual"):
            model = AnalyticRAILModel(dim, num_cls, RAILConfig(variant=variant, hidden_dim=128, seed=1))
            model.update_task(x_seen, y_seen)
            probs_unseen = model.predict_probabilities(x_unseen, w_text)
            self.assertTrue(torch.allclose(probs_unseen.sum(dim=-1), torch.ones(len(x_unseen)), atol=1e-5))
            unseen_acc = (probs_unseen.argmax(dim=-1) == y_unseen).float().mean().item()
            self.assertGreaterEqual(unseen_acc, 0.95, f"RAIL-{variant} crushed unseen transfer: {unseen_acc}")

    def test_xtail_metrics_and_error_decomposition_sum_exactly(self):
        mat = np.array([[80.0, 50.0, 40.0], [79.0, 85.0, 42.0], [78.0, 84.0, 90.0]])
        res = compute_xtail_metrics(mat)
        self.assertAlmostEqual(res["last"], (78.0 + 84.0 + 90.0) / 3.0)
        self.assertAlmostEqual(res["transfer"], (50.0 + (40.0 + 42.0) / 2.0) / 2.0)
        self.assertAlmostEqual(res["average"], mat.mean())

        decomp = decompose_routing_errors(
            true_global_labels=np.array([0, 1, 2, 3, 4, 5]),
            pred_global_labels=np.array([0, 9, 9, 3, 9, 9]),
            true_domain_ids=np.array([0, 0, 1, 2, 2, 2]),
            selected_expert_ids=np.array([0, 0, 0, -1, 0, -1]),
            seen_domain_mask=np.array([True, True, True, False, False, False]),
        )
        bucket_sum = (
            decomp["specialist_error_pct"]
            + decomp["domain_misrouting_error_pct"]
            + decomp["false_hijack_error_pct"]
            + decomp["clip_zero_shot_error_pct"]
        )
        self.assertAlmostEqual(bucket_sum, decomp["total_error_pct"], places=6)

    def test_bootstrap_ood_aurc_and_union_vocab(self):
        a = np.array([1, 1, 1, 1, 0, 1, 1, 1, 1, 1] * 20)
        b = np.array([1, 0, 1, 0, 0, 1, 0, 1, 0, 1] * 20)
        ci = paired_bootstrap_ci(a, b, num_resamples=500, seed=42)
        self.assertGreater(ci.ci_low, 0.0)

        ood = compute_ood_detection_metrics(
            np.linspace(0.7, 1.0, 100),
            np.linspace(0.0, 0.3, 100),
            locked_thresholds={0.90: 0.73},
        )
        self.assertAlmostEqual(ood["auroc"], 1.0)
        self.assertAlmostEqual(ood["fpr95"], 0.0)

        cov, risk, aurc = compute_risk_coverage_curve(np.linspace(0.1, 1.0, 50), np.array([0] * 10 + [1] * 40))
        self.assertGreaterEqual(aurc, 0.0)
        self.assertLess(aurc, 0.25)

        vocab = build_union_vocabulary(
            {"Caltech101": ["airplanes", "sunflower"], "Flowers102": ["sunflower", "rose"]},
            dataset_order=("Caltech101", "Flowers102"),
        )
        self.assertEqual(len(vocab.global_class_names), 3)
        self.assertIn("sunflower", vocab.collisions)

        base_ids, novel_ids = split_base_novel_classes(37)
        self.assertEqual(len(base_ids) + len(novel_ids), 37)
        idx = sample_few_shot_indices([0] * 20 + [1] * 20, shots_per_class=16, seed=1)
        self.assertEqual(len(idx), 32)
        gb2n = compute_gb2n_metrics(np.array([0, 0, 1, 1]), np.array([0, 1, 1, 1]), base_class_ids=[0], oracle_hm=80.0)
        self.assertAlmostEqual(gb2n["base_acc"], 50.0)
        self.assertAlmostEqual(gb2n["novel_acc"], 100.0)


if __name__ == "__main__":
    unittest.main()
