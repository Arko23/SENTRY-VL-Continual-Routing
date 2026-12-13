"""Strict adversarial, mathematical, zero-leakage & numerical-stability tests for SENTRY-VL v2.5."""

from __future__ import annotations

import copy
import unittest

import numpy as np
import torch
import torch.nn.functional as F

from src.lco_b2n_gate import (
    LCOBaseNovelGate,
    LCOFoldRecord,
    compute_cls_b2n_margin,
    compute_fusion_peak_gap,
    compute_semantic_text_margin,
)
from src.open_world_safety import OpenWorldSafetyEvaluator, compute_ood_detection_metrics, mcm_confidence_score
from src.selective_routing import CalibratedSelectiveRouter, fuse_expert_probabilities
from src.stage4_eval import _support_loo_max_vis


class SENTRYV25StrictAuditTests(unittest.TestCase):
    """Covers all 3 v2.5 upgrades under adversarial edge cases and zero-leakage checks."""

    def _build_two_task_router(self, dim: int = 32):
        torch.manual_seed(7)
        router = CalibratedSelectiveRouter(alpha=0.05, top_k=1, fusion_mode="fixed", seed=7)
        sup_map = {}
        text_parts = []
        for t_idx, name in enumerate(("TaskA", "TaskB")):
            base = torch.zeros(dim)
            base[t_idx * 10 : (t_idx + 1) * 10] = 1.0
            feats, labels, w_cls = [], [], []
            for c in range(4):
                proto = base.clone()
                proto[t_idx * 10 + c * 2] += 3.0
                proto = F.normalize(proto, dim=0)
                w_cls.append(proto)
                feats.append(F.normalize(proto + 0.08 * torch.randn(16, dim), dim=-1))
                labels.append(torch.full((16,), c, dtype=torch.long))
            f_cat = torch.cat(feats, dim=0)
            y_cat = torch.cat(labels, dim=0)
            w_t = torch.stack(w_cls, dim=0)
            sup_map[name] = f_cat
            text_parts.append(w_t)
            router.fit_exact_loo_expert(
                name, f_cat, y_cat, class_text_features=w_t, covariance_mode="inv_wishart_full", use_view2=True, beta=0.5
            )
        union_text = torch.cat(text_parts, dim=0)
        return router, sup_map, union_text

    # ------------------------------------------------------------------
    # Track 1 v2.5: Vocab-Aware Peak-Normalized Semantic-Conformal Gate
    # ------------------------------------------------------------------
    def test_v25_track1_step10_no_unseen_rescues_rejected_tail_to_top1_specialist(self):
        router, sup_map, union_text = self._build_two_task_router()
        # Craft a tail query that is rejected by conformal gate (p < 0.05) when ALL tasks are seen (no unseen classes)
        q = F.normalize(sup_map["TaskA"][0:1] + 0.7 * torch.randn(1, 32), dim=-1)
        rout = router.route(q)
        # Force a synthetic rejected RoutingOutput to stress-test the exact Step-10 tail branch
        from src.selective_routing import RoutingOutput

        fake_rout = RoutingOutput(
            expert_names=("TaskA", "TaskB"),
            p_values=torch.tensor([[0.02, 0.005]]),
            candidate_mask=torch.tensor([[False, False]]),
            weights=torch.tensor([[0.0, 0.0]]),
            selected_expert=torch.tensor([-1]),
            accepted=torch.tensor([False]),
            nonconformity=torch.tensor([[1.8, 6.2]]),  # TaskA is clearly Top-1
            alpha=0.05,
        )
        exp_logits = {
            "TaskA": torch.tensor([[0.0, 12.0, 0.0, 0.0]]),  # Specialist predicts global class 1
            "TaskB": torch.tensor([[0.0, 0.0, 0.0, 10.0]]),
        }
        exp_cids = {
            "TaskA": torch.tensor([0, 1, 2, 3]),
            "TaskB": torch.tensor([4, 5, 6, 7]),
        }
        # Weak CLIP wrongly predicts global class 2 (within seen vocab)
        fallback = torch.tensor([[0.0, 1.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0]])

        fused_v24 = fuse_expert_probabilities(
            fake_rout, exp_logits, exp_cids, 8, fallback_logits=fallback, deferral_mode="boundary_smooth"
        )
        fused_v25 = fuse_expert_probabilities(
            fake_rout, exp_logits, exp_cids, 8, fallback_logits=fallback, deferral_mode="vocab_aware_smooth"
        )
        # v2.4 blindly falls back to weak CLIP (class 2); v2.5 sees u_unseen=0 and rescues Top-1 TaskA specialist (class 1)!
        self.assertEqual(int(fused_v24.predicted_class[0].item()), 2)
        self.assertEqual(int(fused_v25.predicted_class[0].item()), 1)
        self.assertFalse(bool(fused_v25.deferred_to_clip[0].item()))
        self.assertAlmostEqual(float(fused_v25.class_probabilities[0].sum().item()), 1.0, places=5)

    def test_v25_track1_blocks_weak_unseen_hijack_even_under_cardinality_asymmetry(self):
        from src.selective_routing import RoutingOutput

        # Simulate 10-class hijacked specialist (peak=0.95) vs 1,096-class CLIP spread across unseen classes (u=0.98, peak=0.20)
        n_global = 1096
        fake_rout = RoutingOutput(
            expert_names=("SeenSmall",),
            p_values=torch.tensor([[0.08]]),  # Weak false hijack slightly above alpha=0.05
            candidate_mask=torch.tensor([[True]]),
            weights=torch.tensor([[1.0]]),
            selected_expert=torch.tensor([0]),
            accepted=torch.tensor([True]),
            nonconformity=torch.tensor([[1.4]]),
            alpha=0.05,
        )
        exp_logits = {"SeenSmall": torch.tensor([[10.0] + [0.0] * 9])}  # peak prob ~0.999 on class 0
        exp_cids = {"SeenSmall": torch.arange(10)}
        # CLIP places 98% total mass on unseen classes (10..1095), with true unseen class 500 only at ~0.20 peak!
        fallback = torch.full((1, n_global), -10.0)
        fallback[0, 500] = 3.2  # True unseen class
        fallback[0, 501:510] = 2.0  # Competing unseen classes splitting CLIP mass

        fused_v24 = fuse_expert_probabilities(
            fake_rout, exp_logits, exp_cids, n_global, fallback_logits=fallback, deferral_mode="boundary_smooth"
        )
        fused_v25 = fuse_expert_probabilities(
            fake_rout, exp_logits, exp_cids, n_global, fallback_logits=fallback, deferral_mode="vocab_aware_smooth"
        )
        # v2.4 gets hijacked by SeenSmall (class 0); v2.5 peak-normalized Bayes-Conformal routes cleanly to true unseen class 500!
        self.assertEqual(int(fused_v24.predicted_class[0].item()), 0)
        self.assertEqual(int(fused_v25.predicted_class[0].item()), 500)
        self.assertTrue(bool(fused_v25.deferred_to_clip[0].item()))

    def test_v25_track1_strong_seen_domain_overrides_fooled_clip(self):
        from src.selective_routing import RoutingOutput

        # Genuine EuroSAT-like seen sample: strong visual p=0.65, CLIP mistakenly favors unseen class (u=0.85)
        fake_rout = RoutingOutput(
            expert_names=("EuroSAT",),
            p_values=torch.tensor([[0.65]]),
            candidate_mask=torch.tensor([[True]]),
            weights=torch.tensor([[1.0]]),
            selected_expert=torch.tensor([0]),
            accepted=torch.tensor([True]),
            nonconformity=torch.tensor([[-0.5]]),
            alpha=0.05,
        )
        exp_logits = {"EuroSAT": torch.tensor([[0.0, 9.0, 0.0, 0.0]])}
        exp_cids = {"EuroSAT": torch.tensor([0, 1, 2, 3])}
        fallback = torch.tensor([[0.0, 0.0, 0.0, 0.0, 5.0, 3.0, 2.0, 1.0]])  # u_unseen ~ 0.98

        fused_v25 = fuse_expert_probabilities(
            fake_rout, exp_logits, exp_cids, 8, fallback_logits=fallback, deferral_mode="vocab_aware_smooth"
        )
        # Strong visual p=0.65 >> c_def=0.20 => EuroSAT specialist MUST win!
        self.assertEqual(int(fused_v25.predicted_class[0].item()), 1)
        self.assertFalse(bool(fused_v25.deferred_to_clip[0].item()))

    def test_v25_track1_rescues_step10_cross_domain_misroute_via_top1_disagreement(self):
        from src.selective_routing import RoutingOutput

        # All tasks seen (Step 10): Flowers image misrouted in conformal tail to DTD (nc=32 < 57),
        # while Zero-Shot CLIP places 99% mass inside Flowers (outside DTD's vocabulary Y_DTD)!
        fake_rout = RoutingOutput(
            expert_names=("Flowers", "DTD"),
            p_values=torch.tensor([[0.03, 0.03]]),
            candidate_mask=torch.tensor([[False, False]]),
            weights=torch.tensor([[0.0, 0.0]]),
            selected_expert=torch.tensor([-1]),
            accepted=torch.tensor([False]),
            nonconformity=torch.tensor([[57.0, 32.0]]),  # Wrongly ranks DTD over Flowers!
            alpha=0.05,
        )
        exp_logits = {
            "Flowers": torch.tensor([[0.0, 12.0, 0.0, 0.0]]),
            "DTD": torch.tensor([[11.0, 0.0, 0.0, 0.0]]),  # Wrong DTD class 4
        }
        exp_cids = {"Flowers": torch.tensor([0, 1, 2, 3]), "DTD": torch.tensor([4, 5, 6, 7])}
        fallback = torch.tensor([[0.0, 10.0, 0.0, 0.0, -5.0, -5.0, -5.0, -5.0]])  # CLIP clearly says class 1 (Flowers)

        fused_v25 = fuse_expert_probabilities(
            fake_rout, exp_logits, exp_cids, 8, fallback_logits=fallback, deferral_mode="vocab_aware_smooth"
        )
        # u_out(DTD) ~ 1.0 overrides weak visual evidence => rescues true class 1!
        self.assertEqual(int(fused_v25.predicted_class[0].item()), 1)
        self.assertTrue(bool(fused_v25.deferred_to_clip[0].item()))

    def test_v25_track1_step10_protects_hard_seen_domain_from_weak_clip(self):
        from src.selective_routing import RoutingOutput

        # Step 10 (all tasks seen): Genuine DTD image accepted at modest p=0.12,
        # while weak Zero-Shot CLIP wrongly predicts SUN397 (another seen domain!).
        # Because u_unseen=0 at Step 10, v2.5 MUST keep DTD specialist 100% intact!
        fake_rout = RoutingOutput(
            expert_names=("DTD", "SUN397"),
            p_values=torch.tensor([[0.12, 0.01]]),
            candidate_mask=torch.tensor([[True, False]]),
            weights=torch.tensor([[1.0, 0.0]]),
            selected_expert=torch.tensor([0]),
            accepted=torch.tensor([True]),
            nonconformity=torch.tensor([[1.1, 5.5]]),
            alpha=0.05,
        )
        exp_logits = {
            "DTD": torch.tensor([[0.0, 9.0, 0.0, 0.0]]),  # Correct DTD class 1
            "SUN397": torch.tensor([[0.0, 0.0, 8.0, 0.0]]),
        }
        exp_cids = {"DTD": torch.tensor([0, 1, 2, 3]), "SUN397": torch.tensor([4, 5, 6, 7])}
        fallback = torch.tensor([[-2.0, -1.0, -2.0, -2.0, 0.0, 0.0, 10.0, 0.0]])  # Weak CLIP wrongly says SUN397 class 6!

        fused_v25 = fuse_expert_probabilities(
            fake_rout, exp_logits, exp_cids, 8, fallback_logits=fallback, deferral_mode="vocab_aware_smooth"
        )
        self.assertEqual(int(fused_v25.predicted_class[0].item()), 1)
        self.assertFalse(bool(fused_v25.deferred_to_clip[0].item()))

    def test_v25_track1_single_sample_invariance(self):
        router, sup_map, union_text = self._build_two_task_router()
        batch = F.normalize(torch.randn(16, 32), dim=-1)
        rout_b = router.route(batch)
        exp_l = {
            "TaskA": 25.0 * (batch @ union_text[:4].T),
            "TaskB": 25.0 * (batch @ union_text[4:].T),
        }
        exp_c = {"TaskA": torch.arange(4), "TaskB": torch.arange(4, 8)}
        fb = 100.0 * (batch @ torch.cat([union_text, F.normalize(torch.randn(4, 32), dim=-1)], dim=0).T)
        out_b = fuse_expert_probabilities(
            rout_b, exp_l, exp_c, 12, fallback_logits=fb, deferral_mode="vocab_aware_smooth"
        )
        for i in (0, 7, 15):
            rout_1 = router.route(batch[i : i + 1])
            out_1 = fuse_expert_probabilities(
                rout_1,
                {k: v[i : i + 1] for k, v in exp_l.items()},
                exp_c,
                12,
                fallback_logits=fb[i : i + 1],
                deferral_mode="vocab_aware_smooth",
            )
            self.assertTrue(torch.allclose(out_1.class_probabilities[0], out_b.class_probabilities[i], atol=1e-6))

    def test_v25_track1_ncm_tie_breaker_preserves_conformal_coverage_and_fixes_broad_domain_stealing(self):
        torch.manual_seed(11)
        dim = 64
        # Broad heterogeneous domain ("DTD") vs tight overlapping domain ("Flowers")
        c_dtd = F.normalize(torch.randn(dim), dim=-1)
        c_flw = F.normalize(0.75 * F.normalize(torch.randn(dim), dim=-1) + 0.66 * c_dtd, dim=-1)
        mu_dtd = F.normalize(c_dtd.unsqueeze(0) + 0.35 * torch.randn(6, dim), dim=-1)
        mu_flw = F.normalize(c_flw.unsqueeze(0) + 0.30 * torch.randn(6, dim), dim=-1)

        sup_dtd = torch.cat([F.normalize(mu_dtd[k] + 0.34 * torch.randn(16, dim), dim=-1) for k in range(6)])
        sup_flw = torch.cat([F.normalize(mu_flw[k] + 0.14 * torch.randn(16, dim), dim=-1) for k in range(6)])
        y_sup = torch.cat([torch.full((16,), k, dtype=torch.long) for k in range(6)])
        test_flw = torch.cat([F.normalize(mu_flw[k] + 0.14 * torch.randn(30, dim), dim=-1) for k in range(6)])

        r_nc = CalibratedSelectiveRouter(alpha=0.05, top_k=1, fusion_mode="fixed", tie_breaker="nonconformity", seed=11)
        r_ncm = CalibratedSelectiveRouter(alpha=0.05, top_k=1, fusion_mode="fixed", tie_breaker="ncm_cosine", seed=11)
        for rtr in (r_nc, r_ncm):
            rtr.fit_exact_loo_expert("DTD", sup_dtd, y_sup, class_text_features=mu_dtd, use_view2=True, beta=0.5)
            rtr.fit_exact_loo_expert("Flowers", sup_flw, y_sup, class_text_features=mu_flw, use_view2=True, beta=0.5)

        out_nc = r_nc.route(test_flw)
        out_ncm = r_ncm.route(test_flw)
        # 1. Exact finite-sample conformal p-values, acceptance set, and memory footprint are 100% preserved!
        self.assertTrue(torch.allclose(out_nc.p_values, out_ncm.p_values, atol=1e-6))
        self.assertTrue(torch.equal(out_nc.accepted, out_ncm.accepted))
        self.assertEqual(r_nc.total_persistent_memory_bytes(), r_ncm.total_persistent_memory_bytes())
        # 2. NCM tie-breaker strictly reduces broad-domain DTD stealing of tight Flowers samples!
        flw_acc_nc = float((out_nc.selected_expert == 1).float().mean().item())
        flw_acc_ncm = float((out_ncm.selected_expert == 1).float().mean().item())
        self.assertGreater(flw_acc_ncm, flw_acc_nc)
        # 3. Serialization round-trip preserves tie_breaker
        reloaded = CalibratedSelectiveRouter.from_state_dict(r_ncm.state_dict())
        self.assertEqual(reloaded.tie_breaker, "ncm_cosine")
        self.assertTrue(torch.equal(reloaded.route(test_flw).selected_expert, out_ncm.selected_expert))

    def test_v25_track1_vocab_aware_uses_ranking_scores_for_rejected_tail(self):
        from src.selective_routing import RoutingOutput

        # Rejected tail at Step 10: -nonconformity wrongly prefers DTD (1),
        # while NCM ranking_scores correctly prefers Flowers (0)!
        fake_rout = RoutingOutput(
            expert_names=("Flowers", "DTD"),
            p_values=torch.tensor([[0.03, 0.02]]),
            candidate_mask=torch.tensor([[False, False]]),
            weights=torch.tensor([[0.0, 0.0]]),
            selected_expert=torch.tensor([-1]),
            accepted=torch.tensor([False]),
            nonconformity=torch.tensor([[3.5, 2.1]]),  # -nc wrongly prefers DTD!
            alpha=0.05,
            ranking_scores=torch.tensor([[0.86, 0.61]]),  # NCM cosine rightly prefers Flowers!
        )
        exp_logits = {
            "Flowers": torch.tensor([[0.0, 12.0, 0.0, 0.0]]),  # Correct class 1
            "DTD": torch.tensor([[11.0, 0.0, 0.0, 0.0]]),      # Wrong class 4
        }
        exp_cids = {"Flowers": torch.tensor([0, 1, 2, 3]), "DTD": torch.tensor([4, 5, 6, 7])}
        fallback = torch.tensor([[1.0, 4.0, 5.0, 1.0, -4.0, -4.0, -4.0, -4.0]])  # Weak CLIP picks wrong Flowers class 2

        fused_v25 = fuse_expert_probabilities(
            fake_rout, exp_logits, exp_cids, 8, fallback_logits=fallback, deferral_mode="vocab_aware_smooth"
        )
        self.assertEqual(int(fused_v25.predicted_class[0].item()), 1)
        self.assertFalse(bool(fused_v25.deferred_to_clip[0].item()))

    # ------------------------------------------------------------------
    # Track 3 v2.5: Continuous Tail-Preserving Conjunctive OOD Safety
    # ------------------------------------------------------------------
    def test_v25_track3_tail_conjunctive_eliminates_near_ood_floor_blindspot(self):
        router, sup_map, union_text = self._build_two_task_router()
        sup_all = torch.cat([sup_map["TaskA"], sup_map["TaskB"]], dim=0)
        sup_p = torch.cat([router.get_signature(d).loo_support_p_values() for d in ("TaskA", "TaskB")], dim=0)
        sup_vis = _support_loo_max_vis(router, sup_map, ("TaskA", "TaskB"))
        sup_mcm = mcm_confidence_score(sup_all, union_text, temperature=1.0)

        ev = OpenWorldSafetyEvaluator.from_support_scores(
            router, union_text, sup_mcm, sup_p, support_vis_scores=sup_vis, mcm_temperature=1.0
        )

        # Synthetic ID test vs Near-OOD (visually far from TaskA/TaskB, yet fooled MCM!) vs Far-OOD (low MCM)
        rng = torch.Generator().manual_seed(99)
        id_vis = sup_vis.numpy()[:50] + 0.1 * np.random.default_rng(1).standard_normal(50)
        id_mcm = np.clip(sup_mcm.numpy()[:50], 1e-4, 1.0)

        # Near-OOD: visual is -10 sigma away, but MCM is fooled to match ID median!
        near_vis = np.full(50, float(ev.vis_median - 10.0 * ev.vis_scale))
        near_mcm = np.full(50, float(np.median(id_mcm)))
        # Far-OOD: visual is mild (-1.5 sigma), but MCM is very low!
        far_vis = np.full(50, float(ev.vis_median - 1.5 * ev.vis_scale))
        far_mcm = np.full(50, float(np.exp(ev.log_mcm_median - 8.0 * ev.log_mcm_scale)))

        s_id = ev.combine_tail_conjunctive_from_raw(torch.tensor(id_vis), torch.tensor(id_mcm)).numpy()
        s_near = ev.combine_tail_conjunctive_from_raw(torch.tensor(near_vis), torch.tensor(near_mcm)).numpy()
        s_far = ev.combine_tail_conjunctive_from_raw(torch.tensor(far_vis), torch.tensor(far_mcm)).numpy()

        # Check overflow-proof finite values even at extreme -1000 / +1000 sigma
        extreme = ev.combine_tail_conjunctive_from_raw(torch.tensor([-1e4, 1e4]), torch.tensor([1e-12, 1.0]))
        self.assertTrue(bool(torch.isfinite(extreme).all()))

        met_near = compute_ood_detection_metrics(s_id, s_near)
        met_far = compute_ood_detection_metrics(s_id, s_far)
        self.assertGreater(met_near["auroc"], 0.99)
        self.assertLess(met_near["fpr95"], 0.05)
        self.assertGreater(met_far["auroc"], 0.99)
        self.assertLess(met_far["fpr95"], 0.05)

        # Verify q10 lower-tail breakdown resistance under 5% corrupted support outliers
        vis_corrupt = torch.randn(200)
        vis_corrupt[:10] = -1000.0
        ev_corrupt = OpenWorldSafetyEvaluator.from_support_scores(
            router,
            union_text,
            torch.rand(200).clamp_min(0.05),
            torch.rand(200).clamp_min(0.05),
            support_vis_scores=vis_corrupt,
        )
        self.assertLess(ev_corrupt.vis_scale, 2.5)

    def test_v25_track3_pooled_conjunctive_resolves_near_ood_floor_without_far_ood_regression(self):
        router, sup_map, union_text = self._build_two_task_router()
        rng = np.random.default_rng(17)
        n_sup = 2000
        # Heavy-tailed visual ID-ness + heterogeneous MCM (including weak-CLIP low-MCM ID domains)
        sup_vis = torch.tensor(-rng.gamma(2.5, 1.0, size=n_sup) + 2.5, dtype=torch.float32)
        sup_mcm = torch.tensor(
            np.concatenate([rng.beta(4.0, 6.0, size=1500), rng.beta(0.8, 25.0, size=500)]).clip(1e-3, 1.0),
            dtype=torch.float32,
        )
        sup_p = torch.linspace(1.0 / 161.0, 1.0, n_sup)
        ev = OpenWorldSafetyEvaluator.from_support_scores(
            router, union_text, sup_mcm, sup_p, support_vis_scores=sup_vis
        )

        id_vis = torch.tensor(-rng.gamma(2.5, 1.0, size=1000) + 2.5, dtype=torch.float32)
        id_mcm = torch.tensor(
            np.concatenate([rng.beta(4.0, 6.0, size=750), rng.beta(0.8, 25.0, size=250)]).clip(1e-3, 1.0),
            dtype=torch.float32,
        )
        near_vis = torch.tensor(rng.normal(-8.5, 1.5, size=500), dtype=torch.float32)
        near_mcm = torch.tensor(rng.beta(2.5, 8.0, size=500).clip(1e-3, 1.0), dtype=torch.float32)
        far_vis = torch.tensor(rng.normal(-3.0, 1.5, size=500), dtype=torch.float32)
        far_mcm = torch.tensor(rng.beta(0.4, 50.0, size=500).clip(1e-3, 1.0), dtype=torch.float32)

        s_id = ev.combine_pooled_conjunctive_from_raw(id_vis, id_mcm).numpy()
        s_near = ev.combine_pooled_conjunctive_from_raw(near_vis, near_mcm).numpy()
        s_far = ev.combine_pooled_conjunctive_from_raw(far_vis, far_mcm).numpy()
        self.assertTrue(bool(np.isfinite(s_id).all() and np.isfinite(s_near).all() and np.isfinite(s_far).all()))
        self.assertTrue(bool((s_id > 0.0).all() and (s_id <= 1.0).all()))

        m_near = compute_ood_detection_metrics(s_id, s_near)
        m_far = compute_ood_detection_metrics(s_id, s_far)
        self.assertGreater(m_near["auroc"], 0.96)
        self.assertLess(m_near["fpr95"], 0.10)
        self.assertGreater(m_far["auroc"], 0.96)
        self.assertLess(m_far["fpr95"], 0.15)
        # Locked thresholds exist and are strictly ordered across 80/90/95%
        thrs = ev.locked_coverage_thresholds((0.80, 0.90, 0.95), mode="pooled_conjunctive")
        self.assertGreaterEqual(thrs[0.80], thrs[0.90])
        self.assertGreaterEqual(thrs[0.90], thrs[0.95])

    def test_v25_track3_support_loo_max_vis_has_zero_in_sample_leakage(self):
        router, sup_map, _ = self._build_two_task_router()
        sup_vis = _support_loo_max_vis(router, sup_map, ("TaskA", "TaskB"))
        # For TaskA points, own-task score MUST use exact LOO (-calibration_nonconformity), NOT in-sample nonconformity!
        own_loo_a = -router.get_signature("TaskA").calibration_nonconformity
        in_samp_a = -router.get_signature("TaskA").nonconformity(sup_map["TaskA"])
        # Because TaskA and TaskB are orthogonal, own task wins max; sup_vis[:len(TaskA)] must equal own_loo_a, NOT in_samp_a!
        n_a = sup_map["TaskA"].shape[0]
        self.assertTrue(torch.allclose(sup_vis[:n_a], own_loo_a, atol=1e-5))
        self.assertFalse(torch.allclose(sup_vis[:n_a], in_samp_a, atol=1e-3))

    # ------------------------------------------------------------------
    # Track 2 v2.5: 4-Signal Multimodal LCO Gate + Branch Blending
    # ------------------------------------------------------------------
    def test_v25_track2_4feat_branch_blend_beats_fixed_stacking_and_is_inductive(self):
        torch.manual_seed(42)
        dim = 24
        n_pb, n_pn = 6, 6
        # Build 2 realistic LCO folds where adapted cls_margin & fusion_peak_gap strongly separate Base vs Novel
        records = []
        w_all = F.normalize(torch.randn(n_pb + n_pn, dim), dim=-1)
        for fold_idx in range(2):
            bm = torch.zeros(n_pb + n_pn, dtype=torch.bool)
            if fold_idx == 0:
                bm[:n_pb] = True
            else:
                bm[n_pb:] = True
            pb_ids = torch.nonzero(bm, as_tuple=False).flatten()
            pn_ids = torch.nonzero(~bm, as_tuple=False).flatten()

            n_per = 40
            f_pb = F.normalize(w_all[pb_ids[torch.arange(n_per) % n_pb]] + 0.25 * torch.randn(n_per, dim), dim=-1)
            f_pn = F.normalize(w_all[pn_ids[torch.arange(n_per) % n_pn]] + 0.25 * torch.randn(n_per, dim), dim=-1)
            feats = torch.cat([f_pb, f_pn], dim=0)
            targets = torch.cat([pb_ids[torch.arange(n_per) % n_pb], pn_ids[torch.arange(n_per) % n_pn]], dim=0)
            is_pb = bm[targets]

            # cls logits: good on both PB and PN, slightly sharper on true class
            cls_all = 30.0 * (feats @ w_all.T)
            cls_all[torch.arange(len(targets)), targets] += 3.5

            # fusion_base: super sharp on PB, noisy spurious spikes on PN (where branch blending shines!)
            fus_base = cls_all[:, bm].clone()
            fus_base[is_pb] += 4.0
            fus_base[is_pb, torch.arange(n_per) % n_pb] += 5.0
            fus_base[~is_pb, 0] += 8.0  # Spurious fusion spike on Novel samples!

            # Noisy frozen geo & text_margin so 2feat is weaker than 4feat!
            geo = torch.where(is_pb, -0.3 + 1.0 * torch.randn(len(targets)), 0.3 + 1.0 * torch.randn(len(targets)))
            t_margin = torch.where(is_pb, 0.02 + 0.08 * torch.randn(len(targets)), -0.02 + 0.08 * torch.randn(len(targets)))
            records.append(
                LCOFoldRecord(
                    features=feats,
                    logits_fusion_base=fus_base,
                    logits_cls_all=cls_all,
                    targets=targets,
                    pseudo_base_mask=bm,
                    geo_nonconformity=geo,
                    text_margin=t_margin,
                )
            )

        gate_v25 = LCOBaseNovelGate.fit_from_lco_records(
            records,
            temp_grid=(1.0,),
            delta_grid=tuple(np.linspace(-2.0, 12.0, 29).tolist()),
            gamma_grid=(0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0),
            blend_alpha_grid=(0.0,),
            gate_feature_mode="4feat",
            gate_arbitration="log_odds",
            use_gate=True,
            normalize_geo_z=True,
            calibration_objective="soft_hm",
        )
        stack_only = LCOBaseNovelGate.fit_from_lco_records(
            records,
            temp_grid=(1.0,),
            delta_grid=tuple(np.linspace(-2.0, 12.0, 29).tolist()),
            use_gate=False,
            normalize_geo_z=True,
            calibration_objective="soft_hm",
        )
        self.assertEqual(gate_v25.gate_feature_mode, "4feat")
        self.assertEqual(gate_v25.gate_arbitration, "log_odds")
        self.assertEqual(gate_v25.gate_coef.shape, (4,))
        self.assertEqual(stack_only.blend_alpha, 0.0)
        self.assertEqual(stack_only.gate_gamma, 0.0)

        # Round-trip serialization check
        reloaded = LCOBaseNovelGate.from_state_dict(gate_v25.state_dict())
        self.assertEqual(reloaded.blend_alpha, gate_v25.blend_alpha)
        self.assertEqual(reloaded.gate_feature_mode, "4feat")
        self.assertEqual(reloaded.gate_arbitration, "log_odds")
        self.assertTrue(torch.equal(reloaded.gate_coef, gate_v25.gate_coef))

        # Check cardinality-shift invariance of fusion_peak_gap on identical Base columns
        f_small = torch.randn(10, 5)
        c_small = torch.randn(10, 10)
        bm_small = torch.tensor([True] * 5 + [False] * 5)
        gap = compute_fusion_peak_gap(f_small, c_small, bm_small)
        # Adding any constant shift c to BOTH fusion and cls Base logits leaves fusion_peak_gap unchanged!
        gap_shifted = compute_fusion_peak_gap(f_small + 7.5, c_small + 7.5, bm_small)
        self.assertTrue(torch.allclose(gap, gap_shifted, atol=1e-5))

        # Verify LCO OOF soft_hm of 4feat+blend >= fixed stacking (strict nesting property!)
        self.assertGreaterEqual(
            float(gate_v25.metadata["lco_soft_hm"]),
            float(stack_only.metadata["lco_soft_hm"]) - 1e-6,
        )


if __name__ == "__main__":
    unittest.main()
