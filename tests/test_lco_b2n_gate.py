"""Unit & zero-leakage tests for Level-2 LCO G-B2N Gate."""

from __future__ import annotations

import copy
import unittest

import torch
import torch.nn.functional as F

from src.lco_b2n_gate import (
    LCOBaseNovelGate,
    LCOFoldRecord,
    compute_semantic_text_margin,
    partition_base_classes_lco,
    predict_leak_free_phase4_margin,
)
from src.selective_routing import ExpertSignature


class LCOGateTests(unittest.TestCase):
    def test_partition_uses_5fold_for_small_base_and_2fold_for_large_base(self):
        small_folds = partition_base_classes_lco([0, 1, 2, 3, 4], seed=42)
        self.assertEqual(len(small_folds), 5)
        for pb, pn in small_folds:
            self.assertEqual(set(pb) & set(pn), set())
            self.assertEqual(set(pb) | set(pn), {0, 1, 2, 3, 4})

        large_folds = partition_base_classes_lco(list(range(20)), seed=42)
        self.assertEqual(len(large_folds), 2)
        for pb, pn in large_folds:
            self.assertEqual(len(pb), 10)
            self.assertEqual(len(pn), 10)
            self.assertEqual(set(pb) & set(pn), set())

    def test_lco_gate_is_inductive_and_immutable_at_test_time(self):
        torch.manual_seed(5)
        dim = 16
        # 4 base classes -> 4 LCO folds; construct clean synthetic OOF records
        w_base = F.normalize(torch.eye(dim)[:4], dim=-1)
        records = []
        for holdout in range(4):
            pb_mask = torch.tensor([c != holdout for c in range(4)], dtype=torch.bool)
            n_val = 40
            targets = torch.arange(4).repeat_interleave(10)
            feats = F.normalize(w_base[targets] + 0.05 * torch.randn(n_val, dim), dim=-1)
            is_pb = pb_mask[targets]
            geo = torch.where(is_pb, torch.full((n_val,), 1.0), torch.full((n_val,), 8.0))
            margin = compute_semantic_text_margin(feats, w_base, pb_mask)
            # Overconfident fusion logits on Pseudo-Base; balanced cls logits on all 4
            logits_cls = 10.0 * (feats @ w_base.T)
            logits_fusion = 25.0 * (feats @ w_base[pb_mask].T)
            records.append(
                LCOFoldRecord(
                    features=feats,
                    logits_fusion_base=logits_fusion,
                    logits_cls_all=logits_cls,
                    targets=targets,
                    pseudo_base_mask=pb_mask,
                    geo_nonconformity=geo,
                    text_margin=margin,
                )
            )

        gate = LCOBaseNovelGate.fit_from_lco_records(records)
        self.assertTrue(gate.fitted)
        before = copy.deepcopy(gate.state_dict())

        # Test on unified 4 Base + 4 Novel classes
        w_all = F.normalize(torch.eye(dim)[:8], dim=-1)
        base_mask_all = torch.tensor([True] * 4 + [False] * 4)
        base_sup = F.normalize(w_all[torch.arange(4).repeat_interleave(16)] + 0.05 * torch.randn(64, dim), dim=-1)
        base_sig = ExpertSignature.fit_exact_loo("b", base_sup, torch.arange(4).repeat_interleave(16))

        test_targets = torch.arange(8).repeat_interleave(5)
        test_feats = F.normalize(w_all[test_targets] + 0.05 * torch.randn(40, dim), dim=-1)
        logits_cls = 10.0 * (test_feats @ w_all.T)
        logits_fusion = 25.0 * (test_feats @ w_all[:4].T)

        unified_batch, g_batch = gate.predict_logits(
            test_feats, logits_fusion, logits_cls, base_mask_all, base_sig, w_all
        )
        unified_single, g_single = gate.predict_logits(
            test_feats[:1], logits_fusion[:1], logits_cls[:1], base_mask_all, base_sig, w_all
        )
        self.assertTrue(torch.allclose(unified_batch[0], unified_single[0], atol=1e-5))
        self.assertTrue(torch.allclose(g_batch[0], g_single[0], atol=1e-5))
        self.assertEqual(gate.temperature, before["temperature"])
        self.assertEqual(gate.stacking_delta, before["stacking_delta"])
        self.assertTrue(torch.equal(gate.gate_coef, before["gate_coef"]))

        # Base images should get higher gate probability than Novel images
        self.assertGreater(g_batch[:20].mean().item(), g_batch[20:].mean().item())

        # Leak-free Phase-4 margin re-run must also be single-sample identical (no test T_calib!)
        p4_batch = predict_leak_free_phase4_margin(test_feats, logits_fusion, logits_cls, base_mask_all, w_all)
        p4_single = predict_leak_free_phase4_margin(test_feats[:1], logits_fusion[:1], logits_cls[:1], base_mask_all, w_all)
        self.assertTrue(torch.allclose(p4_batch[0], p4_single[0], atol=1e-6))

    def test_scale_matched_soft_hm_locks_temperature_and_beats_baselines(self):
        torch.manual_seed(17)
        dim = 32
        # Realistic CLIP narrow-cone prototypes (mean pairwise cos ~ 0.65, true-vs-wrong logit gap ~ 6)
        cone = F.normalize(torch.ones(1, dim), dim=-1)
        w_all = F.normalize(0.80 * cone + 0.35 * torch.randn(16, dim), dim=-1)
        w_base = w_all[:8]
        folds = partition_base_classes_lco(list(range(8)), num_folds=2, seed=42)
        records = []
        for pb_ids, pn_ids in folds:
            pb_mask = torch.zeros(8, dtype=torch.bool)
            pb_mask[pb_ids] = True
            pb_y = torch.tensor(pb_ids, dtype=torch.long).repeat_interleave(4)
            pn_y = torch.tensor(pn_ids, dtype=torch.long).repeat_interleave(16)
            targets = torch.cat([pb_y, pn_y], dim=0)
            is_pb = pb_mask[targets]
            feats = F.normalize(w_base[targets] + 0.25 * torch.randn(targets.numel(), dim), dim=-1)
            c_all = 100.0 * (feats @ w_base.T)
            f_base = c_all[:, pb_mask].clone()
            pb_remap = {c: i for i, c in enumerate(pb_ids)}
            for idx in range(targets.numel()):
                if is_pb[idx]:
                    f_base[idx, pb_remap[int(targets[idx])]] += 3.5
                else:
                    # Realistic per-class overconfident Base peak on Novel samples
                    f_base[idx] += 2.5 + 1.5 * torch.randn(len(pb_ids))
            geo = torch.where(is_pb, torch.full((targets.numel(),), -1.0), torch.full((targets.numel(),), 1.5))
            margin = compute_semantic_text_margin(feats, w_base, pb_mask)
            records.append(
                LCOFoldRecord(
                    features=feats,
                    logits_fusion_base=f_base,
                    logits_cls_all=c_all,
                    targets=targets,
                    pseudo_base_mask=pb_mask,
                    geo_nonconformity=geo,
                    text_margin=margin,
                )
            )

        gate = LCOBaseNovelGate.fit_from_lco_records(records, use_gate=True)
        stack_only = LCOBaseNovelGate.fit_from_lco_records(records, use_gate=False)
        self.assertEqual(gate.temperature, 1.0)
        self.assertEqual(stack_only.temperature, 1.0)
        self.assertEqual(gate.metadata["calibration_objective"], "soft_hm")
        self.assertIn("lco_soft_hm", gate.metadata)
        self.assertGreaterEqual(gate.gate_gamma, 0.5)
        self.assertGreaterEqual(gate.metadata["lco_soft_hm"], stack_only.metadata["lco_soft_hm"])

        for obj in ("soft_hm", "hard_hm", "hybrid_hm"):
            g_obj = LCOBaseNovelGate.fit_from_lco_records(records, calibration_objective=obj)
            self.assertEqual(g_obj.temperature, 1.0)
            self.assertEqual(g_obj.metadata["calibration_objective"], obj)

        with self.assertRaises(ValueError):
            LCOBaseNovelGate.fit_from_lco_records(records, calibration_objective="invalid_obj")


if __name__ == "__main__":
    unittest.main()
