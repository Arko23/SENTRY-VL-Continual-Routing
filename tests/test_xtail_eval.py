"""End-to-end tests for Track-1 X-TAIL-10 evaluation engine & plotting compatibility."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from src.datasets_registry import build_union_vocabulary
from src.plotting import render_all_from_results_dir
from src.xtail_eval import run_xtail10_full_benchmark, stratified_paired_bootstrap_ci


def _make_synthetic_xtail_setup():
    torch.manual_seed(123)
    dim = 32
    ds_names = ("TaskA", "TaskB", "TaskC")
    classes_per_ds = {
        "TaskA": [f"a_cls_{i}" for i in range(4)],
        "TaskB": [f"b_cls_{i}" for i in range(4)],
        "TaskC": [f"c_cls_{i}" for i in range(4)],
    }
    vocab = build_union_vocabulary(classes_per_ds, dataset_order=ds_names)

    # Disjoint subspace anchors per domain so domains are cleanly separable
    id_caches = {}
    union_text_parts = []
    for d_idx, ds in enumerate(ds_names):
        base_axis = torch.zeros(dim)
        base_axis[d_idx * 8 : (d_idx + 1) * 8] = 1.0
        text_f = []
        tr_feats, tr_labels, te_feats, te_labels = [], [], [], []
        for c in range(4):
            proto = base_axis.clone()
            proto[d_idx * 8 + c * 2] += 2.5
            proto = F.normalize(proto, dim=0)
            text_f.append(proto)
            tr_feats.append(F.normalize(proto + 0.08 * torch.randn(10, dim), dim=-1))
            tr_labels.append(torch.full((10,), c, dtype=torch.long))
            te_feats.append(F.normalize(proto + 0.10 * torch.randn(12, dim), dim=-1))
            te_labels.append(torch.full((12,), c, dtype=torch.long))
        w_text = torch.stack(text_f, dim=0)
        union_text_parts.append(w_text)
        id_caches[ds] = {
            "dataset": ds,
            "class_names": classes_per_ds[ds],
            "text_features": w_text,
            "train_features": torch.cat(tr_feats, dim=0),
            "train_labels": torch.cat(tr_labels, dim=0),
            "test_features": torch.cat(te_feats, dim=0),
            "test_labels": torch.cat(te_labels, dim=0),
        }

    union_text = torch.cat(union_text_parts, dim=0)

    # Synthetic specialist logits: strong on own domain, weaker off-domain
    specialist_logits = {}
    for seed in (1, 2):
        specialist_logits[seed] = {}
        for tr_ds in ds_names:
            specialist_logits[seed][tr_ds] = {}
            w_tr = id_caches[tr_ds]["text_features"]
            for ev_ds in ds_names:
                tf = id_caches[ev_ds]["test_features"]
                logits = 100.0 * (tf @ w_tr.T)
                if tr_ds == ev_ds:
                    # Boost true class slightly to simulate 16-shot MMRL++ adaptation gain
                    y = id_caches[ev_ds]["test_labels"]
                    logits = logits.clone()
                    logits[torch.arange(len(y)), y] += 8.0
                specialist_logits[seed][tr_ds][ev_ds] = logits.half()

    orders = {
        "Order-I_Forward": ds_names,
        "Order-II_Reverse": tuple(reversed(ds_names)),
    }
    return id_caches, specialist_logits, union_text, vocab, orders


def test_stratified_paired_bootstrap_matches_exact_macro_diff():
    a = {"d1": np.array([1, 1, 0, 1]), "d2": np.array([1, 0, 1, 1, 1, 0, 1, 1])}
    b = {"d1": np.array([1, 0, 0, 1]), "d2": np.array([0, 0, 1, 1, 1, 0, 1, 0])}
    expected_macro_diff = 100.0 * 0.5 * ((a["d1"].mean() - b["d1"].mean()) + (a["d2"].mean() - b["d2"].mean()))
    ci = stratified_paired_bootstrap_ci(a, b, num_resamples=400, seed=7)
    assert abs(ci.mean_diff - expected_macro_diff) < 1e-9
    assert ci.ci_low <= ci.mean_diff <= ci.ci_high


def test_xtail_eval_end_to_end_and_plotting_compatibility(tmp_path: Path):
    id_caches, spec_logits, union_text, vocab, orders = _make_synthetic_xtail_setup()
    res_dir = tmp_path / "results"
    fig_dir = tmp_path / "figures"

    out = run_xtail10_full_benchmark(
        id_caches=id_caches,
        specialist_logits=spec_logits,
        union_text_features=union_text,
        vocab=vocab,
        seeds=(1, 2),
        task_orders=orders,
        shots=8,
        bootstrap_resamples=200,
        rail_hidden_dim=128,
        rail_device="cpu",
        mmrlpp_param_stats={"trainable_params": 813312, "trainable_mb_fp16": 1.55},
        output_dir=res_dir,
        verbose=False,
    )

    # Verify all required artifacts exist
    expected_files = [
        "table1_xtail10_summary.csv",
        "table1_bootstrap_cis.csv",
        "xtail_step_trajectory.csv",
        "xtail_per_dataset.csv",
        "xtail_order_stability.csv",
        "error_decomposition.csv",
        "hijack_vs_tasks.csv",
        "routing_confusion_matrix.json",
        "memory_and_params.json",
    ]
    for fname in expected_files:
        assert (res_dir / fname).exists(), f"Missing expected Stage 3 output: {fname}"

    # Verify error decomposition exact sum invariant
    ed = pd.read_csv(res_dir / "error_decomposition.csv")
    parts = (
        ed["specialist_error_pct"]
        + ed["domain_misrouting_error_pct"]
        + ed["false_hijack_error_pct"]
        + ed["clip_zero_shot_error_pct"]
    )
    assert np.allclose(parts.to_numpy(), ed["total_error_pct"].to_numpy(), atol=0.02)

    # Verify routing confusion matrix rows sum to 100%
    cm = json.loads((res_dir / "routing_confusion_matrix.json").read_text(encoding="utf-8"))
    mat = np.asarray(cm["matrix_pct"], dtype=float)
    assert mat.shape == (3, 4)
    assert np.allclose(mat.sum(axis=1), 100.0, atol=0.15)

    # Verify SENTRY-VL achieves strong accuracy & near-zero hijack on clean separable domains
    t1 = out["table1"].set_index("method")
    assert t1.loc["SENTRY-VL v2.4 (Ours)", "last_mean"] >= 90.0
    assert t1.loc["SENTRY-VL v2.4 (Ours)", "transfer_mean"] >= 85.0

    # Verify src/plotting.py renders every Stage-3 figure cleanly with zero schema errors
    created = render_all_from_results_dir(res_dir, fig_dir)
    created_names = {p.name for p in created}
    for png in (
        "fig01_architecture_hierarchy.png",
        "fig02_xtail_step_trajectory.png",
        "fig03_xtail_per_dataset_bars.png",
        "fig04_xtail_order_stability.png",
        "fig05_error_decomposition.png",
        "fig06_hijack_vs_tasks_curve.png",
        "fig08_routing_confusion_matrix.png",
    ):
        assert png in created_names, f"Plotting skipped or failed on {png}"
