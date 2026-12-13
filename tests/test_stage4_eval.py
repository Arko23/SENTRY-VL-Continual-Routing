"""Comprehensive unit & zero-leakage tests for Stage 4 evaluation engine (src/stage4_eval.py)."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
import torch.nn.functional as F

from src.datasets_registry import build_union_vocabulary
from src.lco_b2n_gate import LCOBaseNovelGate, partition_base_classes_lco
from src.open_world_safety import OpenWorldSafetyEvaluator, mcm_confidence_score
from src.plotting import render_all_from_results_dir
from src.selective_routing import CalibratedSelectiveRouter
from src.stage4_eval import (
    _chunked_conformal_max_p,
    _chunked_p_from_cal,
    _mcm_p_from_raw,
    aggregate_gb2n_results,
    benchmark_router_latency,
    build_lco_fold_record,
    evaluate_gb2n_single_run,
    run_stage4_ablations_and_pareto,
    run_track3_open_world_safety,
    split_lco_pb_train_val_indices,
)


def _make_synthetic_stage4_fixtures(seed: int = 7):
    """Create lightweight synthetic multi-domain caches + OOD caches + specialist logits."""

    gen = torch.Generator().manual_seed(seed)
    dim = 32
    ds_names = ("OxfordPets", "Flowers102", "EuroSAT", "DTD", "FGVCAircraft", "Caltech101")
    num_cls = 4
    shots = 8
    n_test_per_cls = 6

    id_caches = {}
    domain_class_names = {}
    for d_idx, ds in enumerate(ds_names):
        cls_names = [f"{ds}_cls{c}" for c in range(num_cls)]
        domain_class_names[ds] = cls_names
        # Distinct orthogonal-ish subspace per domain
        base_dirs = torch.zeros(num_cls, dim)
        for c in range(num_cls):
            base_dirs[c, (d_idx * num_cls + c) % dim] = 1.0
            base_dirs[c, (d_idx * 3 + c + 1) % dim] += 0.35
        w_text = F.normalize(base_dirs, dim=-1)

        tr_labels = torch.arange(num_cls).repeat_interleave(shots + 2)
        tr_feats = F.normalize(w_text[tr_labels] + 0.12 * torch.randn(tr_labels.numel(), dim, generator=gen), dim=-1)
        te_labels = torch.arange(num_cls).repeat_interleave(n_test_per_cls)
        te_feats = F.normalize(w_text[te_labels] + 0.14 * torch.randn(te_labels.numel(), dim, generator=gen), dim=-1)

        id_caches[ds] = {
            "dataset": ds,
            "class_names": cls_names,
            "text_features": w_text,
            "train_features": tr_feats,
            "train_labels": tr_labels,
            "test_features": te_feats,
            "test_labels": te_labels,
        }

    vocab = build_union_vocabulary(domain_class_names, dataset_order=ds_names)
    union_text = torch.cat([id_caches[d]["text_features"] for d in ds_names], dim=0)

    # Synthetic specialist logits for seeds [1, 2]
    specialist_logits = {}
    for s in (1, 2):
        specialist_logits[s] = {}
        for tr_ds in ds_names:
            w_tr = id_caches[tr_ds]["text_features"]
            specialist_logits[s][tr_ds] = {}
            for ev_ds in ds_names:
                te_f = id_caches[ev_ds]["test_features"]
                # Own specialist is sharper & cleaner than cross-domain
                scale = 28.0 if tr_ds == ev_ds else 15.0
                specialist_logits[s][tr_ds][ev_ds] = (scale * (te_f @ w_tr.T)).half()

    # Clean OOD caches (Far: KMNIST, FashionMNIST; Near: GTSRB, NINCO)
    ood_caches = {}
    for o_idx, ood_name in enumerate(("KMNIST", "FashionMNIST", "GTSRB", "NINCO")):
        o_cls = [f"{ood_name}_item_{c}" for c in range(3)]
        o_dirs = torch.randn(3, dim, generator=gen)
        # Push OOD directions away from ID axes
        o_dirs[:, :24] *= 0.15
        o_dirs[:, 24:] *= 2.0
        o_w = F.normalize(o_dirs, dim=-1)
        o_y = torch.arange(3).repeat_interleave(10)
        o_f = F.normalize(o_w[o_y] + 0.15 * torch.randn(o_y.numel(), dim, generator=gen), dim=-1)
        ood_caches[ood_name] = {
            "dataset": ood_name,
            "class_names": o_cls,
            "text_features": o_w,
            "test_features": o_f,
            "test_labels": o_y,
        }

    return ds_names, id_caches, ood_caches, vocab, union_text, specialist_logits


class Stage4EvalTests(unittest.TestCase):
    def test_track2_gb2n_scale_invariant_lco_and_aggregation(self):
        torch.manual_seed(11)
        dim = 24
        # 8 classes -> 4 Base, 4 Novel (testing exact LOO geo_z scale invariance!)
        w_all = F.normalize(torch.eye(dim)[:8] + 0.05 * torch.randn(8, dim), dim=-1)
        base_ids = [0, 1, 2, 3]
        base_mask = torch.tensor([True] * 4 + [False] * 4)

        sup_targets = torch.arange(4).repeat_interleave(10)
        sup_feats = F.normalize(w_all[sup_targets] + 0.08 * torch.randn(sup_targets.numel(), dim), dim=-1)
        base_text = w_all[:4]

        folds = partition_base_classes_lco(base_ids, seed=42)
        self.assertEqual(len(folds), 4)  # small-class safeguard (<10 -> LOO class folds)

        records = []
        for f_idx, (pb_ids, _pn_ids) in enumerate(folds):
            pb_mask = torch.zeros(4, dtype=torch.bool)
            pb_mask[pb_ids] = True
            f_cls = 12.0 * (sup_feats @ base_text.T)
            f_fus = 28.0 * (sup_feats @ base_text[pb_mask].T)
            rec = build_lco_fold_record(
                ds_name="EuroSAT",
                fold_idx=f_idx,
                base_support_features=sup_feats,
                base_support_targets=sup_targets,
                base_text_features=base_text,
                pseudo_base_local_ids=pb_ids,
                fold_logits_fusion_base=f_fus,
                fold_logits_cls_all=f_cls,
            )
            # Exact-LOO standardized geo on PB should center near 0 (not raw N-scaled!)
            self.assertLess(abs(float(rec.geo_nonconformity[pb_mask[sup_targets]].median().item())), 0.5)
            records.append(rec)

        te_targets = torch.arange(8).repeat_interleave(8)
        te_feats = F.normalize(w_all[te_targets] + 0.09 * torch.randn(te_targets.numel(), dim), dim=-1)
        te_cls = 12.0 * (te_feats @ w_all.T)
        # Simulate Base-biased MMRL++ fusion over all 8 classes
        te_fus = 28.0 * (te_feats @ w_all.T)
        te_fus[:, :4] += 3.5

        run_out = evaluate_gb2n_single_run(
            ds_name="EuroSAT",
            seed=1,
            base_ids=base_ids,
            lco_records=records,
            base_support_feats=sup_feats,
            base_support_targets=sup_targets,
            base_text_feats=base_text,
            test_feats=te_feats,
            test_targets=te_targets,
            all_text_feats=w_all,
            test_logits_fusion_all=te_fus,
            test_logits_cls_all=te_cls,
        )
        self.assertGreater(run_out["diagnostics"]["gate_base_novel_auroc"], 0.85)
        self.assertGreater(
            run_out["diagnostics"]["gate_mean_base_test"],
            run_out["diagnostics"]["gate_mean_novel_test"],
        )

        # Verify LCOBaseNovelGate state_dict round-trip preserves normalize_geo_z
        g = LCOBaseNovelGate.fit_from_lco_records(records, normalize_geo_z=True)
        g2 = LCOBaseNovelGate.from_state_dict(g.state_dict())
        self.assertTrue(g2.normalize_geo_z)

        with tempfile.TemporaryDirectory() as tmp:
            agg = aggregate_gb2n_results([run_out], bootstrap_resamples=200, output_dir=Path(tmp))
            self.assertEqual(len(agg["table2b_gb2n_summary"]), 8)
            self.assertTrue((Path(tmp) / "gb2n_results.csv").exists())
            self.assertTrue((Path(tmp) / "table2a_standard_b2n.csv").exists())
            self.assertTrue((Path(tmp) / "table2_gb2n_bootstrap_cis.csv").exists())

    def test_track3_ood_ablations_latency_and_end_to_end_plotting(self):
        ds_names, id_caches, ood_caches, vocab, union_text, spec_logits = _make_synthetic_stage4_fixtures()
        orders = {
            "Order-A": ds_names,
            "Order-B": tuple(reversed(ds_names)),
        }
        router_cfg = {
            "alpha": 0.05,
            "top_k": 1,
            "kappa": 0.50,
            "kappa_df": 10.0,
            "low_rank": 8,
            "ridge_lambda": 10.0,
            "logit_scale": 25.0,
            "beta": 0.50,
        }

        with tempfile.TemporaryDirectory() as tmp:
            res_dir = Path(tmp) / "results"
            fig_dir = Path(tmp) / "figures"

            # 1. Track 3 Open-World Clean OOD Safety
            t3 = run_track3_open_world_safety(
                id_caches=id_caches,
                ood_caches=ood_caches,
                union_text_features=union_text,
                vocab=vocab,
                specialist_logits=spec_logits,
                seeds=(1, 2),
                shots=8,
                router_cfg=router_cfg,
                output_dir=res_dir,
                verbose=False,
            )
            self.assertTrue((res_dir / "coverage_calibration.csv").exists())
            self.assertTrue((res_dir / "ood_curves.json").exists())
            self.assertTrue((res_dir / "risk_coverage.json").exists())
            self.assertTrue((res_dir / "table3_ood_safety.csv").exists())
            self.assertTrue((res_dir / "table3_ood_step5.csv").exists())
            self.assertEqual(len(t3["vocab_audit"]), 4)
            # Conjunctive AUROC on separated synthetic OOD should be strong
            all_ood_sentry = t3["table3_ood_safety"][
                (t3["table3_ood_safety"]["ood_group"] == "All-OOD (5 Datasets)")
                & (t3["table3_ood_safety"]["method"] == "SENTRY-VL Conjunctive (Ours)")
            ]
            self.assertGreater(float(all_ood_sentry["auroc_mean"].iloc[0]), 0.80)

            # 2. 11-Row Ablations + Memory Pareto + Alpha-Sensitivity Frontier
            ab = run_stage4_ablations_and_pareto(
                id_caches=id_caches,
                specialist_logits=spec_logits,
                union_text_features=union_text,
                vocab=vocab,
                seeds=(1, 2),
                task_orders=orders,
                router_cfg=router_cfg,
                shots=8,
                rail_reference_rows=[
                    {"method": "RAIL-Dual", "memory_mb_per_task": 15.3125, "accuracy": 66.85},
                    {"method": "RAIL-Primal", "memory_mb_per_task": 15.3125, "accuracy": 67.17},
                ],
                alpha_sweep=(0.01, 0.05, 0.15),
                output_dir=res_dir,
                verbose=False,
            )
            self.assertEqual(len(ab["ablations_11row"]), 14)
            self.assertIn("13. + Vocab-Aware Smooth (No NCM Tie)", set(ab["ablations_11row"]["variant"]))
            self.assertIn("14. Full SENTRY-VL v2.5 (Ours)", set(ab["ablations_11row"]["variant"]))
            self.assertEqual(len(ab["memory_pareto"]), 7)
            self.assertEqual(len(ab["alpha_sensitivity_pareto"]), 3)
            self.assertEqual(int(ab["alpha_sensitivity_pareto"]["is_primary_locked"].sum()), 1)

            # 3. Latency benchmark sanity
            r = CalibratedSelectiveRouter(alpha=0.05, top_k=1, fusion_mode="fixed")
            for ds in ds_names:
                c = id_caches[ds]
                r.fit_exact_loo_expert(
                    ds, c["train_features"][:32], c["train_labels"][:32], class_text_features=c["text_features"]
                )
            lat = benchmark_router_latency(r, id_caches[ds_names[0]]["test_features"], num_warmup=1, num_iters=3)
            self.assertIn("router_per_image_ms_t1", lat)
            self.assertIn("router_per_image_ms_t6", lat)
            self.assertGreater(lat["router_per_image_ms_t6"], 0.0)

            # 4. End-to-End Plotting Compatibility Check (Figs 01, 07, 10, 11, 12 from real Stage-4 schemas!)
            self.assertTrue((res_dir / "risk_coverage_id_only.json").exists())
            self.assertTrue((res_dir / "table4_ablation_bootstrap_cis.csv").exists())
            rendered = render_all_from_results_dir(res_dir, fig_dir)
            names = {p.name for p in rendered}
            for expected in (
                "fig07_conformal_coverage_calibration.png",
                "fig10_ood_roc_and_pr_curves.png",
                "fig11_risk_coverage_aurc.png",
                "fig12_ablation_and_memory_pareto.png",
            ):
                self.assertIn(expected, names)
                self.assertGreater((fig_dir / expected).stat().st_size, 15_000)

    def test_fast_chunked_scoring_and_searchsorted_match_exact_reference(self):
        torch.manual_seed(23)
        # Include exact ties in calibration scores to verify boundary behavior of searchsorted(right=False)
        cal = torch.tensor([0.1, 0.2, 0.2, 0.5, 0.8, 1.0, 1.0], dtype=torch.float32)
        q = torch.tensor([-0.5, 0.1, 0.2, 0.35, 0.8, 1.0, 2.0], dtype=torch.float32)
        ref_p = ((cal.unsqueeze(0) >= q.unsqueeze(1)).sum(dim=1).float() + 1.0) / (cal.numel() + 1.0)
        fast_p = _chunked_p_from_cal(q, cal)
        self.assertTrue(torch.allclose(ref_p, fast_p, atol=1e-7))

        # Verify chunked OpenWorldSafetyEvaluator scoring matches direct calls bit-for-bit
        ds_names, id_caches, _ood_caches, _vocab, union_text, _spec_logits = _make_synthetic_stage4_fixtures(seed=9)
        r = CalibratedSelectiveRouter(alpha=0.05, top_k=1, fusion_mode="fixed")
        sup_f_parts, sup_p_parts = [], []
        for ds in ds_names[:3]:
            c = id_caches[ds]
            sig = r.fit_exact_loo_expert(
                ds, c["train_features"][:32], c["train_labels"][:32], class_text_features=c["text_features"]
            )
            sup_f_parts.append(c["train_features"][:32])
            sup_p_parts.append(sig.loo_support_p_values())
        sup_f_all = torch.cat(sup_f_parts, dim=0)
        sup_p_all = torch.cat(sup_p_parts, dim=0)
        sup_mcm = mcm_confidence_score(sup_f_all, union_text)
        ev = OpenWorldSafetyEvaluator.from_support_scores(r, union_text, sup_mcm, sup_p_all)

        q_feats = torch.cat([id_caches[ds]["test_features"] for ds in ds_names], dim=0)
        p_spec_fast = _chunked_conformal_max_p(r, q_feats, chunk_size=17)
        raw_mcm = mcm_confidence_score(q_feats, union_text).numpy()
        p_mcm_fast = _mcm_p_from_raw(ev, raw_mcm)
        conj_fast = np.sqrt(np.maximum(p_spec_fast, 1e-12) * np.maximum(p_mcm_fast, 1e-12))
        disj_fast = np.maximum(p_spec_fast, p_mcm_fast)

        self.assertTrue(np.allclose(p_spec_fast, ev.score_conformal_max_p(q_feats).numpy(), atol=1e-6))
        self.assertTrue(np.allclose(conj_fast, ev.score_conjunctive(q_feats).numpy(), atol=1e-6))
        self.assertTrue(np.allclose(disj_fast, ev.score_disjunctive(q_feats).numpy(), atol=1e-6))

    def test_bayes_lco_gate_and_12_4_split_beat_calibrated_stacking_under_base_bias(self):
        torch.manual_seed(41)
        dim = 48
        # Realistic CLIP geometry: all 20 classes share a strong domain mean direction (~0.80 cosine)
        dom_mean = F.normalize(torch.ones(dim), dim=-1)
        class_dirs = F.normalize(torch.eye(dim)[:20], dim=-1)
        w_all = F.normalize(0.82 * dom_mean + 0.57 * class_dirs, dim=-1)
        v_all = F.normalize(w_all + 0.14 * torch.randn(20, dim), dim=-1)

        base_ids = list(range(10))
        base_text = w_all[:10]

        # 16 shots per Base class (strict 16-shot budget)
        raw_labels = torch.arange(10).repeat_interleave(16)
        base_sup_indices = list(range(raw_labels.numel()))
        sup_feats = F.normalize(v_all[raw_labels] + 0.16 * torch.randn(raw_labels.numel(), dim), dim=-1)

        folds = partition_base_classes_lco(base_ids, seed=83)
        self.assertEqual(len(folds), 2)

        # Simulate realistic scale-100 MMRL++ fold logits:
        # - logits_cls has +3.0 residual Base bias and weaker Base alignment
        # - logits_fusion is sharp on Base visual prototypes with +9.0 Base logit bias
        records = []
        for f_idx, (pb_ids, _pn_ids) in enumerate(folds):
            pb_train, lco_eval = split_lco_pb_train_val_indices(
                base_sup_indices, raw_labels.tolist(), pb_ids, val_shots_per_class=4, seed=4100 + f_idx
            )
            self.assertEqual(len(set(pb_train) & set(lco_eval)), 0)
            self.assertEqual(len(pb_train), 5 * 12)
            self.assertEqual(len(lco_eval), 5 * 4 + 5 * 16)

            pb_mask = torch.zeros(10, dtype=torch.bool)
            pb_mask[pb_ids] = True
            ev_f = sup_feats[lco_eval]
            ev_y = raw_labels[lco_eval]
            ev_cls = 100.0 * (ev_f @ base_text.T)
            ev_cls[:, pb_mask] += 3.0
            ev_fus_pb = 100.0 * (ev_f @ v_all[:10][pb_mask].T) + 9.0

            rec = build_lco_fold_record(
                ds_name="DTD",
                fold_idx=f_idx,
                base_support_features=ev_f,
                base_support_targets=ev_y,
                base_text_features=base_text,
                pseudo_base_local_ids=pb_ids,
                fold_logits_fusion_base=ev_fus_pb,
                fold_logits_cls_all=ev_cls,
                pb_fit_features=sup_feats[pb_train],
                pb_fit_targets=raw_labels[pb_train],
            )
            records.append(rec)

        te_y = torch.arange(20).repeat_interleave(40)
        te_f = F.normalize(v_all[te_y] + 0.16 * torch.randn(te_y.numel(), dim), dim=-1)
        te_cls = 100.0 * (te_f @ w_all.T)
        te_cls[:, :10] += 3.0
        te_fus_all = 100.0 * (te_f @ w_all.T)
        te_fus_all[:, :10] = 100.0 * (te_f @ v_all[:10].T) + 9.0

        out = evaluate_gb2n_single_run(
            ds_name="DTD",
            seed=1,
            base_ids=base_ids,
            lco_records=records,
            base_support_feats=sup_feats,
            base_support_targets=raw_labels,
            base_text_feats=base_text,
            test_feats=te_f,
            test_targets=te_y,
            all_text_feats=w_all,
            test_logits_fusion_all=te_fus_all,
            test_logits_cls_all=te_cls,
            delta_grid=tuple(np.linspace(-2.0, 16.0, 37).tolist()),
        )
        hm_by_m = {r["method"]: r["hm"] for r in out["gb2n_rows"]}
        # SENTRY-VL LCO (bounded cross-fitted Bayes gate) beats Naive Fusion, Class-Only, Phase-4, and Stacking!
        self.assertGreater(hm_by_m["SENTRY-VL LCO (Ours)"], hm_by_m["MMRL++ Naive Fusion"] + 10.0)
        self.assertGreater(hm_by_m["SENTRY-VL LCO (Ours)"], hm_by_m["MMRL++ Class-Only"] + 10.0)
        self.assertGreater(hm_by_m["SENTRY-VL LCO (Ours)"], hm_by_m["Leak-Free Phase-4"] + 5.0)
        self.assertGreater(hm_by_m["SENTRY-VL LCO (Ours)"], hm_by_m["Calibrated Stacking"])
        self.assertGreater(out["diagnostics"]["gate_base_novel_auroc"], 0.90)


if __name__ == "__main__":
    unittest.main()
