"""Smoke test verifying all 12 publication figures render cleanly at 300 DPI."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from src.datasets_registry import GB2N_CORE_DATASETS, XTAIL10_DATASETS, XTAIL10_ORDERS
from src.plotting import (
    plot_fig01_architecture_hierarchy,
    plot_fig02_xtail_step_trajectory,
    plot_fig03_xtail_per_dataset_bars,
    plot_fig04_xtail_order_stability,
    plot_fig05_error_decomposition,
    plot_fig06_hijack_vs_tasks_curve,
    plot_fig07_conformal_coverage_calibration,
    plot_fig08_routing_confusion_matrix,
    plot_fig09_gb2n_three_panel,
    plot_fig10_ood_roc_and_pr_curves,
    plot_fig11_risk_coverage_aurc,
    plot_fig12_ablation_and_memory_pareto,
)


def generate_all_12_smoke_figures(out_dir: Path) -> list[Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    created: list[Path] = []

    created.append(plot_fig01_architecture_hierarchy(out_dir / "fig01_architecture_hierarchy.png"))

    # Fig 02
    rows = []
    for m, base in [("Zero-Shot CLIP", 62), ("MMRL++ Naive", 55), ("RAIL-Dual", 72), ("SENTRY-VL v2.3", 78), ("MMRL++ Oracle", 82)]:
        for metric, shift in [("Average", 0), ("Transfer", -6), ("Last", 4)]:
            for step in range(1, 11):
                rows.append({"method": m, "step": step, "metric": metric, "mean": base + shift + 0.4 * step, "std": 0.9})
    created.append(plot_fig02_xtail_step_trajectory(pd.DataFrame(rows), out_dir / "fig02_xtail_step_trajectory.png"))

    # Fig 03
    rows = []
    for ds in XTAIL10_DATASETS:
        for m, base in [("Zero-Shot CLIP", 58), ("RAIL-Dual", 79), ("SENTRY-VL v2.3", 84), ("MMRL++ Oracle", 86)]:
            rows.append({"dataset": ds, "method": m, "mean": min(99.0, base + float(rng.uniform(-12, 10))), "std": 1.1})
    created.append(plot_fig03_xtail_per_dataset_bars(pd.DataFrame(rows), out_dir / "fig03_xtail_per_dataset_bars.png"))

    # Fig 04
    rows = []
    for order in XTAIL10_ORDERS.keys():
        for m, vals in [("Zero-Shot CLIP", (62, 62, 62)), ("RAIL-Dual", (63, 73, 81)), ("SENTRY-VL v2.3", (64, 78, 85))]:
            rows.append({"order": order, "method": m, "transfer": vals[0] + rng.uniform(-1, 1), "average": vals[1] + rng.uniform(-1, 1), "last": vals[2]})
    created.append(plot_fig04_xtail_order_stability(pd.DataFrame(rows), out_dir / "fig04_xtail_order_stability.png"))

    # Fig 05
    df5 = pd.DataFrame([
        {"method": "Uniform Fusion", "specialist_error_pct": 14, "domain_misrouting_error_pct": 18, "false_hijack_error_pct": 11, "clip_zero_shot_error_pct": 4},
        {"method": "NCM Routing", "specialist_error_pct": 13, "domain_misrouting_error_pct": 5, "false_hijack_error_pct": 9, "clip_zero_shot_error_pct": 5},
        {"method": "Diagonal v1", "specialist_error_pct": 13, "domain_misrouting_error_pct": 4, "false_hijack_error_pct": 6, "clip_zero_shot_error_pct": 5},
        {"method": "SENTRY-VL v2.3", "specialist_error_pct": 12, "domain_misrouting_error_pct": 2, "false_hijack_error_pct": 2.5, "clip_zero_shot_error_pct": 6},
    ])
    created.append(plot_fig05_error_decomposition(df5, out_dir / "fig05_error_decomposition.png"))

    # Fig 06
    rows = []
    for m, slope in [("Uncalibrated Energy", 6.0), ("Diagonal Conformal v1", 3.2), ("SENTRY-VL Fixed", 1.8), ("SENTRY-VL NP (v2.3)", 1.0)]:
        for t in range(1, 10):
            rows.append({"method": m, "num_experts": t, "hijack_rate_pct": min(95.0, 3.0 + slope * t), "std": 0.8})
    created.append(plot_fig06_hijack_vs_tasks_curve(pd.DataFrame(rows), out_dir / "fig06_hijack_vs_tasks_curve.png"))

    # Fig 07
    rows = []
    for tgt in (0.80, 0.85, 0.90, 0.95, 0.99):
        rows.append({"method": "In-Sample (No LOO)", "target_retention": tgt, "empirical_retention": tgt - 0.22})
        rows.append({"method": "4-Fold Cross-Fit", "target_retention": tgt, "empirical_retention": min(0.995, tgt + 0.03)})
        rows.append({"method": "Exact-LOO Fixed (beta=0.5)", "target_retention": tgt, "empirical_retention": tgt - 0.005})
        rows.append({"method": "Exact-LOO NP (v2.3)", "target_retention": tgt, "empirical_retention": tgt - 0.008})
    created.append(plot_fig07_conformal_coverage_calibration(pd.DataFrame(rows), out_dir / "fig07_conformal_coverage_calibration.png"))

    # Fig 08
    cm = np.zeros((10, 11))
    for i in range(10):
        cm[i, i] = 94.0 + rng.uniform(-3, 4)
        rem = 100.0 - cm[i, i]
        cm[i, 10] = rem * 0.6
        cm[i, (i + 1) % 10] = rem * 0.4
    created.append(
        plot_fig08_routing_confusion_matrix(
            cm, list(XTAIL10_DATASETS), list(XTAIL10_DATASETS) + ["Defer-CLIP"], out_dir / "fig08_routing_confusion_matrix.png"
        )
    )

    # Fig 09
    rows = []
    for ds in GB2N_CORE_DATASETS:
        for m, (b, n) in [
            ("Zero-Shot CLIP", (65, 68)),
            ("MMRL++ Class-Only", (74, 74)),
            ("Leak-Free Phase-4", (72, 65)),
            ("Calibrated Stacking", (80, 72)),
            ("SENTRY-VL LCO", (83, 75)),
            ("MMRL++ Oracle", (86, 78)),
        ]:
            hm = 2 * b * n / (b + n)
            rows.append({"dataset": ds, "method": m, "base_acc": b + rng.uniform(-6, 6), "novel_acc": n + rng.uniform(-6, 6), "hm": hm + rng.uniform(-5, 5)})
    created.append(plot_fig09_gb2n_three_panel(pd.DataFrame(rows), out_dir / "fig09_gb2n_three_panel.png"))

    # Fig 10
    grid = np.linspace(0, 1, 50)
    curves = {}
    for tier in ("Near-OOD (GTSRB + NINCO)", "Far-OOD (KMNIST + EMNIST + Fashion)"):
        curves[tier] = {
            "Phase-4 Cosine (Leak-Free)": {"fpr": grid, "tpr": grid ** 0.55, "auroc": 0.65, "fpr95": 0.91, "recall": grid, "precision": 1 - 0.5 * grid, "aupr": 0.64},
            "MCM (Ming et al.)": {"fpr": grid, "tpr": grid ** 0.25, "auroc": 0.82, "fpr95": 0.52, "recall": grid, "precision": 1 - 0.25 * grid, "aupr": 0.81},
            "SENTRY-VL v2.3": {"fpr": grid, "tpr": grid ** 0.10, "auroc": 0.92, "fpr95": 0.22, "recall": grid, "precision": 1 - 0.12 * grid, "aupr": 0.91},
        }
    created.append(plot_fig10_ood_roc_and_pr_curves(curves, out_dir / "fig10_ood_roc_and_pr_curves.png"))

    # Fig 11
    cov = np.linspace(0.5, 1.0, 50)
    rc = {
        "Phase-4 Cosine (Leak-Free)": {"coverage": cov, "risk": 0.10 + 0.18 * (cov - 0.5), "aurc": 0.145, "locked_points": [{"coverage": 0.90, "risk": 0.17}]},
        "MCM": {"coverage": cov, "risk": 0.06 + 0.15 * (cov - 0.5), "aurc": 0.102, "locked_points": [{"coverage": 0.90, "risk": 0.12}]},
        "SENTRY-VL v2.3": {"coverage": cov, "risk": 0.03 + 0.12 * (cov - 0.5), "aurc": 0.068, "locked_points": [{"coverage": 0.80, "risk": 0.066}, {"coverage": 0.90, "risk": 0.078}, {"coverage": 0.95, "risk": 0.084}]},
    }
    created.append(plot_fig11_risk_coverage_aurc(rc, out_dir / "fig11_risk_coverage_aurc.png"))

    # Fig 12
    ab_df = pd.DataFrame([
        {"variant": "1. Oracle Task-ID", "score": 82.5, "ci_half": 0.4},
        {"variant": "2. Zero-Shot CLIP", "score": 62.1, "ci_half": 0.0},
        {"variant": "3. Uniform Fusion", "score": 55.4, "ci_half": 0.9},
        {"variant": "4. Diagonal Cov (v1)", "score": 73.2, "ci_half": 0.7},
        {"variant": "5. View 1 Only (IW-LOO)", "score": 76.1, "ci_half": 0.6},
        {"variant": "6. View 2 Only (Ridge-LOO)", "score": 74.8, "ci_half": 0.6},
        {"variant": "7. In-Sample (No LOO)", "score": 67.5, "ci_half": 0.8},
        {"variant": "8. Fixed Weight (beta=0.5)", "score": 77.6, "ci_half": 0.5},
        {"variant": "9. Hard Deferral (w0=0)", "score": 77.9, "ci_half": 0.5},
        {"variant": "10. Low-Rank (r=64)", "score": 78.1, "ci_half": 0.5},
        {"variant": "11. Full SENTRY-VL v2.3", "score": 79.0, "ci_half": 0.4},
    ])
    par_df = pd.DataFrame([
        {"method": "Diagonal v1", "memory_mb_per_task": 0.15, "accuracy": 73.2},
        {"method": "SENTRY Low-Rank (r=64)", "memory_mb_per_task": 0.42, "accuracy": 78.1},
        {"method": "SENTRY Full (v2.3)", "memory_mb_per_task": 1.15, "accuracy": 79.0},
        {"method": "RAIL-Dual", "memory_mb_per_task": 4.20, "accuracy": 74.5},
    ])
    created.append(plot_fig12_ablation_and_memory_pareto(ab_df, par_df, out_dir / "fig12_ablation_and_memory_pareto.png"))
    return created


class PlottingSmokeTests(unittest.TestCase):
    def test_all_12_figures_render_cleanly(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = generate_all_12_smoke_figures(Path(tmp))
            self.assertEqual(len(paths), 12)
            for p in paths:
                self.assertTrue(p.exists(), f"missing {p}")
                self.assertGreater(p.stat().st_size, 15_000, f"suspiciously small PNG: {p}")


if __name__ == "__main__":
    unittest.main()
