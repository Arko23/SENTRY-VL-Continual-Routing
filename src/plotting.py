"""Publication-grade 300-DPI zero-overlap plotting engine for SENTRY-VL v2.3.

Generates all 12 figures specified in ``docs/SENTRY_VL_V2_EXECUTION_PLAN.md``
with strict visual hygiene:
- Colorblind-safe Okabe-Ito academic palette.
- External legends (top header or right margin) so no legend ever occludes data.
- Automatic vertical headroom and spaced annotations so no lines or labels overlap.
- CLI entrypoint: ``python -m src.plotting --results-dir results --output-dir results/figures``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


PALETTE = {
    "sentry": "#0072B2",      # Royal Blue (Ours)
    "rail": "#009E73",        # Teal Green
    "oracle": "#333333",      # Charcoal
    "clip": "#888888",        # Neutral Gray
    "naive": "#D55E00",       # Vermilion
    "phase4": "#E69F00",      # Amber
    "diag": "#CC79A7",        # Muted Purple
    "smooth": "#56B4E9",      # Sky Blue
    "accent": "#004D40",      # Deep Pine
}

SERIES_COLORS = [
    "#0072B2",  # Royal Blue
    "#009E73",  # Teal Green
    "#D55E00",  # Vermilion
    "#CC79A7",  # Muted Purple
    "#E69F00",  # Amber
    "#56B4E9",  # Sky Blue
    "#222222",  # Charcoal
    "#7F7F7F",  # Slate Gray
    "#004D40",  # Deep Pine
    "#8C564B",  # Warm Brown
    "#E76F51",  # Coral
    "#3B528B",  # Indigo
]


def _method_color(method: str, idx: int) -> str:
    """Assign consistent colorblind-safe Okabe-Ito colors across all figures."""

    u = method.upper()
    if "ORACLE" in u:
        return "#222222"
    if ("SENTRY" in u or "EXACT-LOO FIXED" in u) and "V2.5" in u:
        return "#0072B2"
    if "SENTRY" in u and "V2.4" in u:
        return "#3B528B"
    if ("SENTRY" in u or "EXACT-LOO FIXED" in u) and (
        "OURS" in u or "V2.3" in u or "CONJ" in u or "FIXED" in u or "LCO" in u
    ):
        return "#0072B2"
    if "LOW-RANK" in u:
        return "#56B4E9"
    if ("SENTRY" in u or "EXACT-LOO" in u) and "NP" in u:
        return "#E76F51"
    if "SENTRY" in u:
        return "#56B4E9"
    if "IN-SAMPLE" in u:
        return "#D55E00"
    if "CROSS-FIT" in u or "DIAGONAL" in u:
        return "#CC79A7"
    if "RAIL-DUAL" in u:
        return "#004D40"
    if "RAIL" in u or "MCM" in u or "CLASS-ONLY" in u:
        return "#009E73"
    if "STACKING" in u:
        return "#56B4E9"
    if "PHASE-4" in u or "NCM" in u:
        return "#E69F00"
    if "ZERO-SHOT" in u and "ENERGY" in u:
        return "#8C564B"
    if "ZERO-SHOT" in u or "CLIP" in u:
        return "#7F7F7F"
    if "NAIVE" in u:
        return "#D55E00"
    if "ENERGY" in u:
        return "#8C564B"
    return SERIES_COLORS[idx % len(SERIES_COLORS)]


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10.5,
            "axes.titlesize": 12.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "axes.labelweight": "bold",
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "savefig.dpi": 300,
        }
    )


def _save_fig(fig: plt.Figure, out_path: Path) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Fig 01: 3-Level Probabilistic Hierarchical Architecture Diagram
# ---------------------------------------------------------------------------


def plot_fig01_architecture_hierarchy(out_path: Path) -> Path:
    _apply_style()
    fig, ax = plt.subplots(figsize=(14.5, 6.6))
    ax.set_xlim(0, 15.0)
    ax.set_ylim(0, 7.4)
    ax.axis("off")

    def box(x: float, y: float, w: float, h: float, title: str, body: str, fc: str, ec: str) -> None:
        patch = mpatches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.14,rounding_size=0.18",
            facecolor=fc,
            edgecolor=ec,
            linewidth=1.8,
        )
        ax.add_patch(patch)
        ax.text(
            x + w / 2,
            y + h * 0.70,
            title,
            ha="center",
            va="center",
            fontsize=10.2,
            fontweight="bold",
            color="#111111",
        )
        ax.text(
            x + w / 2,
            y + h * 0.30,
            body,
            ha="center",
            va="center",
            fontsize=8.6,
            color="#222222",
        )

    def arrow(x1: float, y1: float, x2: float, y2: float, label: str = "", lx: float = 0.0, ly: float = 0.0) -> None:
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>,head_width=0.25,head_length=0.45", lw=1.6, color="#333333"),
        )
        if label:
            ax.text(
                lx,
                ly,
                label,
                ha="center",
                va="center",
                fontsize=8.4,
                fontweight="bold",
                color="#222222",
                bbox=dict(boxstyle="round,pad=0.20", fc="white", ec="#CCCCCC", alpha=0.96),
            )

    ax.text(
        7.5,
        7.05,
        "SENTRY-VL v2.5: Risk-Controlled 3-Level Hierarchical Continual VLM Architecture",
        ha="center",
        va="center",
        fontsize=13.0,
        fontweight="bold",
        color="#111111",
    )

    box(0.3, 4.45, 2.4, 1.55, "Unlabelled Input x", "Frozen CLIP ViT-B/16\nz = normalize(phi(x))", "#F0F4F8", "#334E68")
    box(
        3.35,
        4.25,
        3.85,
        1.95,
        "Level 1: Exact-LOO Conformal Gate",
        "View 1: Inv-Wishart Mahalanobis LOO\nView 2: CLIP-Ridge Residual LOO\nFixed Robust-z Fusion (beta=0.50) -> p_j(z)",
        "#E1F0FA",
        "#0072B2",
    )
    box(
        8.85,
        4.55,
        5.05,
        1.65,
        "Level 2: Intra-Domain LCO Gate (G-B2N)",
        "Sparse Official MMRL++ Specialist (Top-1 in A(z))\nReal 2-Fold/5-Fold LCO: Fusion vs. Class Branch",
        "#E3F6EE",
        "#009E73",
    )
    box(
        8.85,
        2.35,
        5.05,
        1.45,
        "Generalist Fallback (Tier-1 Deferral)",
        "Frozen Zero-Shot CLIP (E_0) over Union Vocab Y_all\nBoundary-Smooth Blending Protects Unseen Transfer",
        "#FFF4E5",
        "#E69F00",
    )
    box(
        3.35,
        0.35,
        11.2,
        1.25,
        "Level 3: Decoupled Open-World Safety Track (Track 3 Only — Never Hurts X-TAIL Transfer)",
        "Conjunctive Pre-Test Calibrated Score S_safe(z) = sqrt(max_j p_j(z) * p_0^MCM(z))  |  Abstain (-1) on Clean OOD",
        "#FCEAEF",
        "#CC79A7",
    )

    arrow(2.86, 5.22, 3.20, 5.22)
    arrow(7.36, 5.38, 8.70, 5.38, "A(z) != empty", 8.03, 5.82)
    arrow(5.28, 4.10, 8.70, 3.08, "A(z) = empty (Defer)", 6.45, 3.10)
    # Clean orthogonal outer-right connector from Level 2 -> Level 3 (never crosses Generalist box)
    ax.plot([14.06, 14.42, 14.42], [5.38, 5.38, 1.88], color="#333333", lw=1.6)
    arrow(14.42, 1.95, 14.42, 1.75)
    # Direct connector from Generalist Fallback -> Level 3
    arrow(11.38, 2.20, 11.38, 1.75)

    return _save_fig(fig, out_path)


# ---------------------------------------------------------------------------
# Fig 02: X-TAIL-10 Step-by-Step Continual Trajectory (Steps 1 -> 10)
# ---------------------------------------------------------------------------


def plot_fig02_xtail_step_trajectory(df: pd.DataFrame, out_path: Path) -> Path:
    """Expected columns: method, step, metric ('Average'|'Transfer'|'Last'), mean, std."""

    _apply_style()
    metrics = ["Average", "Transfer", "Last"]
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.6), constrained_layout=True)
    methods = list(dict.fromkeys(df["method"].tolist()))

    has_v25 = any("V2.5" in str(m).upper() for m in methods)
    for m_idx, metric_name in enumerate(metrics):
        ax = axes[m_idx]
        sub_m = df[df["metric"] == metric_name]
        for idx, method in enumerate(methods):
            row = sub_m[sub_m["method"] == method].sort_values("step")
            if row.empty:
                continue
            color = _method_color(method, idx)
            u_m = method.upper()
            is_top_sentry = ("SENTRY" in u_m and "V2.5" in u_m) if has_v25 else ("SENTRY" in u_m and ("OURS" in u_m or "V2" in u_m))
            is_prev_v24 = has_v25 and "SENTRY" in u_m and "V2.4" in u_m
            lw = 2.8 if is_top_sentry else 1.8
            ls = "--" if ("ORACLE" in u_m or is_prev_v24) else "-"
            zord = 7 if is_top_sentry else (5 if ("ORACLE" in u_m or is_prev_v24) else 3)
            ax.plot(
                row["step"],
                row["mean"],
                marker="o",
                markersize=4.5,
                linewidth=lw,
                linestyle=ls,
                color=color,
                zorder=zord,
                label=method,
            )
            if "std" in row.columns and (row["std"] > 0).any():
                ax.fill_between(
                    row["step"],
                    row["mean"] - row["std"],
                    row["mean"] + row["std"],
                    color=color,
                    alpha=0.14,
                )
        ax.set_title(f"X-TAIL-10 {metric_name} Accuracy")
        ax.set_xlabel("Continual Task Step (t)")
        if m_idx == 0:
            ax.set_ylabel("Accuracy (%)")
        ax.set_xticks(sorted(sub_m["step"].unique()))
        ymin, ymax = ax.get_ylim()
        ax.set_ylim(max(0.0, ymin - 2.0), min(102.0, ymax + 4.0))

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.12),
        ncol=min(len(labels), 5),
        frameon=False,
    )
    return _save_fig(fig, out_path)


# ---------------------------------------------------------------------------
# Fig 03: X-TAIL-10 Per-Dataset Grouped Bar Chart
# ---------------------------------------------------------------------------


def plot_fig03_xtail_per_dataset_bars(df: pd.DataFrame, out_path: Path) -> Path:
    """Expected columns: dataset, method, mean, std."""

    _apply_style()
    datasets = list(dict.fromkeys(df["dataset"].tolist()))
    methods = list(dict.fromkeys(df["method"].tolist()))
    n_ds, n_m = len(datasets), len(methods)

    fig, ax = plt.subplots(figsize=(14.5, 5.4), constrained_layout=True)
    x = np.arange(n_ds)
    width = 0.80 / max(1, n_m)

    for m_idx, method in enumerate(methods):
        sub = df[df["method"] == method].set_index("dataset")
        means = [float(sub.loc[d, "mean"]) if d in sub.index else 0.0 for d in datasets]
        stds = [float(sub.loc[d, "std"]) if d in sub.index and "std" in sub.columns else 0.0 for d in datasets]
        offset = (m_idx - (n_m - 1) / 2.0) * width
        color = _method_color(method, m_idx)
        ax.bar(
            x + offset,
            means,
            width=width * 0.92,
            yerr=stds if any(s > 0 for s in stds) else None,
            capsize=2.5,
            label=method,
            color=color,
            edgecolor="white",
            linewidth=0.5,
        )

    ax.set_title("X-TAIL-10 Final Task-Free Accuracy per Dataset (Last Step)")
    ax.set_ylabel("Top-1 Accuracy (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(datasets, rotation=25, ha="right")
    ax.set_ylim(0, 108)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.17), ncol=min(n_m, 4), frameon=False)
    return _save_fig(fig, out_path)


# ---------------------------------------------------------------------------
# Fig 04: X-TAIL-10 Task-Order Stability (4 Task Orders)
# ---------------------------------------------------------------------------


def plot_fig04_xtail_order_stability(df: pd.DataFrame, out_path: Path) -> Path:
    """Expected columns: order, method, transfer, average, last."""

    _apply_style()
    orders = list(dict.fromkeys(df["order"].tolist()))
    methods = list(dict.fromkeys(df["method"].tolist()))
    if len(methods) > 7:
        preferred = [
            "Zero-Shot CLIP",
            "RAIL-Primal",
            "RAIL-Dual",
            "MMRL++ Naive Fusion",
            "Diagonal Conformal (v1)",
            "SENTRY-VL v2.4 (Ours)",
            "SENTRY-VL v2.5 (Ours)",
            "MMRL++ Oracle",
        ]
        filtered = [m for m in preferred if m in methods]
        if len(filtered) >= 4:
            methods = filtered
    metrics = [("transfer", "Transfer (%)"), ("average", "Average (%)"), ("last", "Last (%)")]

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.8), constrained_layout=True)
    x = np.arange(len(orders))
    width = 0.78 / max(1, len(methods))

    for col_idx, (col_key, col_title) in enumerate(metrics):
        ax = axes[col_idx]
        for m_idx, method in enumerate(methods):
            sub = df[df["method"] == method].set_index("order")
            vals = [float(sub.loc[o, col_key]) if o in sub.index else 0.0 for o in orders]
            offset = (m_idx - (len(methods) - 1) / 2.0) * width
            ax.bar(
                x + offset,
                vals,
                width=width * 0.9,
                color=_method_color(method, m_idx),
                label=method,
            )
        ax.set_title(col_title)
        ax.set_xticks(x)
        ax.set_xticklabels([o.replace("_", "\n") for o in orders], rotation=18, ha="right")
        ax.set_ylim(0, 105)
        if col_idx == 0:
            ax.set_ylabel("Accuracy (%)")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.12), ncol=min(len(labels), 5), frameon=False)
    return _save_fig(fig, out_path)


# ---------------------------------------------------------------------------
# Fig 05: Routing-Error Decomposition Stacked Bar Chart
# ---------------------------------------------------------------------------


def plot_fig05_error_decomposition(df: pd.DataFrame, out_path: Path) -> Path:
    """Expected columns: method, specialist_error_pct, domain_misrouting_error_pct, false_hijack_error_pct, clip_zero_shot_error_pct."""

    _apply_style()
    methods = df["method"].tolist()
    x = np.arange(len(methods))
    components = [
        ("specialist_error_pct", "Specialist Classification Error", "#0072B2"),
        ("domain_misrouting_error_pct", "Seen-Domain Misrouting Error", "#D55E00"),
        ("false_hijack_error_pct", "Unseen-Domain False Hijack Error", "#CC79A7"),
        ("clip_zero_shot_error_pct", "CLIP Zero-Shot Error (Deferred)", "#E69F00"),
    ]

    fig, ax = plt.subplots(figsize=(10.5, 5.2), constrained_layout=True)
    bottom = np.zeros(len(methods), dtype=float)
    for col, label, color in components:
        vals = df[col].to_numpy(dtype=float)
        ax.bar(x, vals, width=0.55, bottom=bottom, label=label, color=color, edgecolor="white")
        bottom += vals

    for idx, total in enumerate(bottom):
        ax.text(idx, total + 0.9, f"{total:.1f}%", ha="center", va="bottom", fontsize=9.2, fontweight="bold")

    ax.set_title("X-TAIL-10 Total Error Decomposition by Source (Lower Is Better)", pad=44)
    ax.set_ylabel("Error Share of Test Stream (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=20, ha="right")
    ax.set_ylim(0, max(bottom.max() * 1.18, 10.0))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.14), ncol=2, frameon=False)
    return _save_fig(fig, out_path)


# ---------------------------------------------------------------------------
# Fig 06: Unseen-Domain False Hijack Rate as Expert Pool Grows (t = 1 -> 9)
# ---------------------------------------------------------------------------


def plot_fig06_hijack_vs_tasks_curve(df: pd.DataFrame, out_path: Path) -> Path:
    """Expected columns: method, num_experts, hijack_rate_pct, std (optional)."""

    _apply_style()
    fig, ax = plt.subplots(figsize=(9.5, 4.8), constrained_layout=True)
    methods = list(dict.fromkeys(df["method"].tolist()))

    has_v25_h = any("V2.5" in str(m).upper() for m in methods)
    for idx, method in enumerate(methods):
        sub = df[df["method"] == method].sort_values("num_experts")
        color = _method_color(method, idx)
        u_m = method.upper()
        is_top = ("SENTRY" in u_m and "V2.5" in u_m) if has_v25_h else ("SENTRY" in u_m and ("OURS" in u_m or "FIXED" in u_m))
        is_prev = has_v25_h and "SENTRY" in u_m and "V2.4" in u_m
        lw = 2.8 if is_top else 1.8
        ls = "--" if is_prev else "-"
        ax.plot(sub["num_experts"], sub["hijack_rate_pct"], marker="s", lw=lw, linestyle=ls, color=color, label=method)
        if "std" in sub.columns and (sub["std"] > 0).any():
            ax.fill_between(
                sub["num_experts"],
                sub["hijack_rate_pct"] - sub["std"],
                sub["hijack_rate_pct"] + sub["std"],
                color=color,
                alpha=0.14,
            )

    ax.set_title("Unseen-Domain Specialist Hijack Rate vs. Growing Expert Pool")
    ax.set_xlabel("Number of Registered Continual Specialists (t)")
    ax.set_ylabel("False Hijack Rate on Unseen Domains (%)")
    ax.set_xticks(sorted(df["num_experts"].unique()))
    ymin, ymax = ax.get_ylim()
    ax.set_ylim(max(0.0, ymin - 2.0), min(105.0, ymax + 6.0))
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=False)
    return _save_fig(fig, out_path)


# ---------------------------------------------------------------------------
# Fig 07: Conformal Coverage Calibration Reliability Plot
# ---------------------------------------------------------------------------


def plot_fig07_conformal_coverage_calibration(df: pd.DataFrame, out_path: Path) -> Path:
    """Expected columns: method, target_retention, empirical_retention."""

    _apply_style()
    fig, ax = plt.subplots(figsize=(8.8, 5.2), constrained_layout=True)
    grid = np.linspace(0.75, 1.0, 50)
    ax.plot(grid * 100, grid * 100, "k--", lw=1.5, label="Ideal Target (1 - alpha)")
    ax.plot(grid * 100, np.maximum(0.0, (2 * grid - 1.0)) * 100, "k:", lw=1.4, label="Jackknife+ Bound (1 - 2*alpha)")

    methods = list(dict.fromkeys(df["method"].tolist()))
    for idx, method in enumerate(methods):
        sub = df[df["method"] == method].sort_values("target_retention")
        is_primary = "EXACT-LOO FIXED" in method.upper() or "OURS" in method.upper()
        ax.plot(
            sub["target_retention"] * 100.0,
            sub["empirical_retention"] * 100.0,
            marker="o",
            lw=2.6 if is_primary else 1.8,
            color=_method_color(method, idx),
            zorder=6 if is_primary else 3,
            label=method,
        )

    ax.set_title("Conformal Coverage Calibration: Target vs. Achieved In-Domain Retention")
    ax.set_xlabel("Nominal Target In-Domain Retention: 1 - alpha (%)")
    ax.set_ylabel("Empirical Held-Out In-Domain Retention (%)")
    ax.set_xlim(77, 100.5)
    ax.set_ylim(45, 102)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=False)
    return _save_fig(fig, out_path)


# ---------------------------------------------------------------------------
# Fig 08: Level-1 Domain Routing Confusion Matrix (10 x 11 Heatmap)
# ---------------------------------------------------------------------------


def plot_fig08_routing_confusion_matrix(
    matrix_pct: np.ndarray,
    row_labels: Sequence[str],
    col_labels: Sequence[str],
    out_path: Path,
) -> Path:
    _apply_style()
    mat = np.asarray(matrix_pct, dtype=float)
    fig, ax = plt.subplots(figsize=(11.5, 8.2), constrained_layout=True)
    im = ax.imshow(mat, cmap="Blues", vmin=0.0, vmax=100.0, aspect="auto")

    ax.set_xticks(np.arange(len(col_labels)))
    ax.set_yticks(np.arange(len(row_labels)))
    ax.set_xticklabels(col_labels, rotation=32, ha="right")
    ax.set_yticklabels(row_labels)
    ax.set_xlabel("Predicted Level-1 Route (Specialist or CLIP Deferral)")
    ax.set_ylabel("Ground-Truth Domain")
    ax.set_title("Level-1 Task-Free Domain Routing Confusion Matrix (%)")
    ax.grid(False)

    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            if val >= 0.5 or i == j:
                txt_color = "white" if val >= 55.0 else "#111111"
                ax.text(j, i, f"{val:.1f}", ha="center", va="center", fontsize=8.4, color=txt_color, fontweight="bold" if i == j else "normal")

    cbar = fig.colorbar(im, ax=ax, shrink=0.86, pad=0.02)
    cbar.set_label("Assignment Share (%)")
    return _save_fig(fig, out_path)


# ---------------------------------------------------------------------------
# Fig 09: Generalized Base-to-Novel (G-B2N) 3-Panel Bar Chart (Base / Novel / HM)
# ---------------------------------------------------------------------------


def plot_fig09_gb2n_three_panel(df: pd.DataFrame, out_path: Path) -> Path:
    """Expected columns: dataset, method, base_acc, novel_acc, hm."""

    _apply_style()
    datasets = list(dict.fromkeys(df["dataset"].tolist()))
    methods = list(dict.fromkeys(df["method"].tolist()))
    panels = [("base_acc", "Base Accuracy (%)"), ("novel_acc", "Novel Accuracy (%)"), ("hm", "Harmonic Mean (HM %)")]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.0), constrained_layout=True)
    x = np.arange(len(datasets))
    width = 0.80 / max(1, len(methods))

    for p_idx, (col, title) in enumerate(panels):
        ax = axes[p_idx]
        for m_idx, method in enumerate(methods):
            sub = df[df["method"] == method].set_index("dataset")
            vals = [float(sub.loc[d, col]) if d in sub.index else 0.0 for d in datasets]
            offset = (m_idx - (len(methods) - 1) / 2.0) * width
            ax.bar(
                x + offset,
                vals,
                width=width * 0.92,
                color=_method_color(method, m_idx),
                edgecolor="white",
                linewidth=0.5,
                label=method,
            )
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(datasets, rotation=26, ha="right")
        ax.set_ylim(0, 108)
        if p_idx == 0:
            ax.set_ylabel("Accuracy (%)")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=min(len(labels), 4), frameon=False)
    return _save_fig(fig, out_path)


# ---------------------------------------------------------------------------
# Fig 10: Open-World OOD ROC & Precision-Recall Curves (Near-OOD & Far-OOD)
# ---------------------------------------------------------------------------


def plot_fig10_ood_roc_and_pr_curves(
    curves_by_tier: Mapping[str, Mapping[str, Dict[str, object]]],
    out_path: Path,
) -> Path:
    """``curves_by_tier[tier][method]`` holds fpr, tpr, auroc, fpr95, recall, precision, aupr."""

    _apply_style()
    tiers = list(curves_by_tier.keys())
    fig, axes = plt.subplots(len(tiers), 2, figsize=(13.0, 4.6 * len(tiers)), constrained_layout=True)
    if len(tiers) == 1:
        axes = np.array([axes])

    for r_idx, tier in enumerate(tiers):
        ax_roc, ax_pr = axes[r_idx, 0], axes[r_idx, 1]
        ax_roc.plot([0, 1], [0, 1], "k--", lw=1.0, alpha=0.5)
        for m_idx, (method, payload) in enumerate(curves_by_tier[tier].items()):
            color = _method_color(method, m_idx)
            is_primary = "SENTRY" in method.upper() and ("CONJ" in method.upper() or "OURS" in method.upper() or "V2" in method.upper())
            lw = 2.7 if is_primary else 1.8
            zord = 6 if is_primary else 3
            ax_roc.plot(
                payload["fpr"],
                payload["tpr"],
                lw=lw,
                color=color,
                zorder=zord,
                label=f"{method} (AUC={payload['auroc']:.3f}, FPR95={payload['fpr95']:.2f})",
            )
            ax_pr.plot(
                payload["recall"],
                payload["precision"],
                lw=lw,
                color=color,
                zorder=zord,
                label=f"{method} (AUPR={payload['aupr']:.3f})",
            )
        ax_roc.set_title(f"{tier} — ROC", fontsize=11.0)
        ax_roc.set_xlabel("False Positive Rate (OOD Accepted)")
        ax_roc.set_ylabel("True Positive Rate (ID Retained)")
        ax_roc.legend(loc="lower right", fontsize=8.3, frameon=True, framealpha=0.92)

        ax_pr.set_title(f"{tier} — PR Curve (OOD)", fontsize=11.0)
        ax_pr.set_xlabel("OOD Recall")
        ax_pr.set_ylabel("OOD Precision")
        ax_pr.set_ylim(-0.03, 1.05)
        if "NEAR" in tier.upper():
            ax_pr.legend(loc="upper right", fontsize=8.2, frameon=True, framealpha=0.94)
        else:
            ax_pr.legend(loc="center", bbox_to_anchor=(0.48, 0.52), fontsize=8.2, frameon=True, framealpha=0.94)

    return _save_fig(fig, out_path)


# ---------------------------------------------------------------------------
# Fig 11: Selective Classification Risk-Coverage Curve (AURC)
# ---------------------------------------------------------------------------


def plot_fig11_risk_coverage_aurc(
    curves: Mapping[str, Dict[str, object]],
    out_path: Path,
) -> Path:
    """``curves[method]`` holds coverage, risk, aurc, and optional locked_points."""

    _apply_style()
    fig, ax = plt.subplots(figsize=(10.2, 5.2), constrained_layout=True)

    # Determine clean x-axis lower bound so pre-test locked points on mixed ID+OOD streams never clip
    min_locked_cov = 50.0
    for payload in curves.values():
        for pt in payload.get("locked_points", []):
            min_locked_cov = min(min_locked_cov, float(pt["coverage"]) * 100.0)
    x_min = max(20.0, min(50.0, np.floor((min_locked_cov - 6.0) / 5.0) * 5.0))

    has_v25_rc = any("V2.5" in str(m).upper() for m in curves.keys())
    for idx, (method, payload) in enumerate(curves.items()):
        color = _method_color(method, idx)
        u_m = method.upper()
        is_primary = ("SENTRY" in u_m and ("V2.5" in u_m or "OURS" in u_m)) if has_v25_rc else ("SENTRY" in u_m and ("OURS" in u_m or "V2" in u_m))
        is_prev_rc = has_v25_rc and "SENTRY" in u_m and "V2.4" in u_m
        lw = 2.7 if is_primary else 1.8
        ls = "--" if is_prev_rc else "-"
        zord = 6 if is_primary else (4 if is_prev_rc else 3)
        cov = np.asarray(payload["coverage"]) * 100.0
        risk = np.asarray(payload["risk"]) * 100.0
        mask = cov >= x_min
        ax.plot(cov[mask], risk[mask], lw=lw, linestyle=ls, color=color, zorder=zord, label=f"{method} (AURC={payload['aurc']:.4f})")
        for pt in payload.get("locked_points", []):
            ax.scatter([pt["coverage"] * 100.0], [pt["risk"] * 100.0], s=55, color=color, edgecolor="black", zorder=zord + 1)

    ymin, ymax = ax.get_ylim()
    ax.set_ylim(max(0.0, ymin - 1.0), ymax + 2.5)
    for target_c in (80, 90, 95):
        ax.axvline(target_c, color="#666666", linestyle=":", lw=1.0, alpha=0.6)
        ax.text(target_c + 0.4, ax.get_ylim()[0] + 0.6, f"{target_c}%", fontsize=8.5, color="#555555")

    ax.set_title("Open-World Selective Classification Risk-Coverage Curve (Lower Is Better)")
    ax.set_xlabel("Coverage (% of Samples Answered Without Abstaining)")
    ax.set_ylabel("Selective Classification Error Risk (%)")
    ax.set_xlim(x_min, 101)
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=False)
    return _save_fig(fig, out_path)


# ---------------------------------------------------------------------------
# Fig 12: 11-Row Ablation Waterfall + Persistent Memory vs. Accuracy Pareto
# ---------------------------------------------------------------------------


def plot_fig12_ablation_and_memory_pareto(
    ablation_df: pd.DataFrame,
    pareto_df: pd.DataFrame,
    out_path: Path,
) -> Path:
    """Left panel: horizontal bar of all 11 ablations with 95% CIs; Right: Memory vs Accuracy Pareto."""

    _apply_style()
    fig, (ax_ab, ax_par) = plt.subplots(
        1, 2, figsize=(15.0, 6.0), gridspec_kw={"width_ratios": [1.35, 1.0]}, constrained_layout=True
    )

    # Left: 11-row horizontal ablation bars
    y_pos = np.arange(len(ablation_df))
    vals = ablation_df["score"].to_numpy(dtype=float)
    errs = ablation_df["ci_half"].to_numpy(dtype=float) if "ci_half" in ablation_df.columns else np.zeros_like(vals)
    colors = [
        PALETTE["sentry"]
        if "FULL SENTRY" in v.upper()
        else (
            PALETTE["oracle"]
            if "ORACLE" in v.upper()
            else (
                PALETTE["smooth"]
                if "LOW-RANK" in v.upper()
                else (PALETTE["naive"] if ("IN-SAMPLE" in v.upper() or "UNIFORM" in v.upper()) else "#6C8EBF")
            )
        )
        for v in ablation_df["variant"].tolist()
    ]
    ax_ab.barh(y_pos, vals, xerr=errs, height=0.66, color=colors, capsize=3, edgecolor="white")
    ax_ab.set_yticks(y_pos)
    ax_ab.set_yticklabels(ablation_df["variant"].tolist())
    ax_ab.invert_yaxis()
    ax_ab.set_xlabel("X-TAIL-10 Average Accuracy (%)")
    ax_ab.set_title(f"{len(ablation_df)}-Variant Component Ablation (with 95% Bootstrap CIs)")
    max_x = float((vals + errs).max())
    ax_ab.set_xlim(0, max_x * 1.18)
    for idx, (v, e) in enumerate(zip(vals, errs)):
        ax_ab.text(v + e + max_x * 0.015, idx, f"{v:.1f}%", va="center", ha="left", fontsize=8.8, fontweight="bold")

    # Right: Memory (MB/task) vs. Accuracy Pareto plot (connect only non-dominated Pareto frontier)
    p_sorted = pareto_df.sort_values(["memory_mb_per_task", "accuracy"]).reset_index(drop=True)
    frontier_x, frontier_y = [], []
    best_acc = -float("inf")
    for _, row in p_sorted.iterrows():
        if float(row["accuracy"]) >= best_acc:
            best_acc = float(row["accuracy"])
            frontier_x.append(float(row["memory_mb_per_task"]))
            frontier_y.append(float(row["accuracy"]))
    ax_par.plot(frontier_x, frontier_y, linestyle="--", color="#555555", lw=1.5, alpha=0.80, label="Pareto Frontier")

    mem_vals = p_sorted["memory_mb_per_task"].to_numpy(dtype=float)
    pos_mems = mem_vals[mem_vals > 0]
    use_log_x = pos_mems.size >= 2 and (float(pos_mems.max()) / max(float(pos_mems.min()), 1e-4) > 8.0)
    if use_log_x:
        ax_par.set_xscale("log")

    # Smart non-overlapping label offsets (handles tied x such as RAIL-Dual & RAIL-Primal cleanly)
    n_pts = len(p_sorted)
    for idx, row in p_sorted.iterrows():
        method_str = str(row["method"])
        c = _method_color(method_str, int(idx))
        x_val = float(row["memory_mb_per_task"])
        y_val = float(row["accuracy"])
        ax_par.scatter(x_val, y_val, s=120, color=c, edgecolor="black", zorder=5)

        is_rightmost = x_val >= float(mem_vals.max()) * 0.85
        if is_rightmost:
            # Stagger vertical direction if multiple methods share rightmost memory (e.g. RAIL-Dual / RAIL-Primal)
            tied_before = int(((p_sorted.iloc[: int(idx)]["memory_mb_per_task"] >= x_val * 0.95)).sum())
            dx, dy = (-12, -16 if tied_before == 0 else 14)
            ha = "right"
        elif "LOW-RANK" in method_str.upper():
            is_r128 = "128" in method_str
            dx, dy, ha = (6, -24, "left") if is_r128 else (14, -4, "left")
        elif "FULL" in method_str.upper() or "OURS" in method_str.upper():
            dx, dy, ha = (14, 0, "left")
        elif "DIAGONAL" in method_str.upper():
            dx, dy, ha = (0, -20, "center")
        else:
            dx = 12
            dy = -14 if int(idx) == 0 else (14 if (int(idx) % 2 == 1) else -14)
            ha = "left"
        ax_par.annotate(
            method_str,
            (x_val, y_val),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=ha,
            fontsize=8.6,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.20", fc="white", ec="#CCCCCC", alpha=0.95),
        )
    ax_par.set_title("Persistent Routing Memory vs. X-TAIL Average Accuracy")
    ax_par.set_xlabel("Persistent Routing Metadata per Task (MB, fp16, log scale)" if use_log_x else "Persistent Routing Metadata per Task (MB, fp16)")
    ax_par.set_ylabel("X-TAIL-10 Average Accuracy (%)")
    ax_par.legend(loc="lower right", frameon=True, framealpha=0.92)
    ymin, ymax = ax_par.get_ylim()
    ax_par.set_ylim(ymin - 1.4, ymax + 2.0)
    if use_log_x:
        ax_par.set_xlim(float(pos_mems.min()) * 0.55, float(pos_mems.max()) * 2.2)
    else:
        xmin, xmax = ax_par.get_xlim()
        ax_par.set_xlim(max(0.0, xmin - 0.15), xmax * 1.15)

    return _save_fig(fig, out_path)


# ---------------------------------------------------------------------------
# Fig 13: Alpha-Sensitivity Transfer-Last Frontier + O(1) Latency Breakdown
# ---------------------------------------------------------------------------


def plot_fig13_alpha_pareto_and_latency(
    alpha_df: pd.DataFrame,
    latency_payload: Mapping[str, object],
    table1_df: Optional[pd.DataFrame],
    out_path: Path,
) -> Path:
    """Left: Risk-controlled Transfer vs. Last Pareto frontier across alpha; Right: O(1) vs O(T) latency."""

    _apply_style()
    fig, (ax_p, ax_l) = plt.subplots(1, 2, figsize=(14.4, 5.4), gridspec_kw={"width_ratios": [1.18, 1.0]}, constrained_layout=True)

    # Left panel: Transfer vs Last Pareto frontier
    df_a = alpha_df.sort_values("alpha").reset_index(drop=True)
    tr = df_a["transfer_mean"].to_numpy(dtype=float)
    la = df_a["last_mean"].to_numpy(dtype=float)
    al = df_a["alpha"].to_numpy(dtype=float)
    hm = df_a["hm_transfer_last"].to_numpy(dtype=float) if "hm_transfer_last" in df_a.columns else (2 * tr * la / np.maximum(tr + la, 1e-6))

    ax_p.plot(tr, la, color=PALETTE["sentry"], lw=2.5, marker="o", markersize=7.5, zorder=4, label="SENTRY-VL v2.5 Risk Frontier")
    for idx, (x, y, a_val, h_val) in enumerate(zip(tr, la, al, hm)):
        is_primary = bool(df_a.loc[idx, "is_primary_locked"]) if "is_primary_locked" in df_a.columns else (abs(a_val - 0.05) < 1e-6)
        if is_primary:
            ax_p.scatter([x], [y], s=190, marker="*", color=PALETTE["sentry"], edgecolor="black", linewidth=1.0, zorder=7, label="Primary Locked (alpha=0.05)")
            ax_p.annotate(
                f"alpha={a_val:.2f} (Locked)\nHM={h_val:.2f}%",
                (x, y),
                xytext=(-14, -30),
                textcoords="offset points",
                ha="right",
                fontsize=8.3,
                fontweight="bold",
                color=PALETTE["sentry"],
                bbox=dict(boxstyle="round,pad=0.22", fc="#EBF5FB", ec=PALETTE["sentry"], alpha=0.95),
                arrowprops=dict(arrowstyle="->", color=PALETTE["sentry"], lw=1.0),
            )
        elif abs(a_val - 0.10) < 1e-6:
            ax_p.scatter([x], [y], s=105, marker="o", color="#56B4E9", edgecolor="black", linewidth=1.0, zorder=6)
            ax_p.annotate(
                f"alpha={a_val:.2f}\nHM={h_val:.2f}%",
                (x, y),
                xytext=(12, 10),
                textcoords="offset points",
                ha="left",
                fontsize=8.2,
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.20", fc="white", ec="#56B4E9", alpha=0.95),
                arrowprops=dict(arrowstyle="->", color="#56B4E9", lw=1.0),
            )
        elif a_val in (0.01, 0.02, 0.20, 0.30):
            dx, dy, ha = ((-8, -16, "center") if a_val == 0.01 else ((0, 10, "center") if a_val == 0.02 else ((-12, -3, "right") if a_val == 0.20 else (-12, -4, "right"))))
            ax_p.annotate(f"a={a_val:.2f}", (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, fontsize=8.0, color="#333333")

    if table1_df is not None and not table1_df.empty:
        t1 = table1_df.set_index("method")
        for m_name, mk, col, off in [
            ("RAIL-Primal", "D", PALETTE["rail"], (12, 10)),
            ("RAIL-Dual", "s", PALETTE["accent"], (12, -16)),
        ]:
            if m_name in t1.index:
                rx = float(t1.loc[m_name, "transfer_mean"])
                ry = float(t1.loc[m_name, "last_mean"])
                rhm = float(t1.loc[m_name, "hm_transfer_last"]) if "hm_transfer_last" in t1.columns else (2.0 * rx * ry / max(rx + ry, 1e-6))
                ax_p.scatter([rx], [ry], s=110, marker=mk, color=col, edgecolor="black", zorder=6, label=f"{m_name} (HM={rhm:.2f}%)")
                ax_p.annotate(
                    f"{m_name}\n({rx:.1f}, {ry:.1f})",
                    (rx, ry),
                    xytext=off,
                    textcoords="offset points",
                    ha="left",
                    fontsize=8.0,
                    fontweight="bold",
                    color=col,
                    bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=col, alpha=0.95),
                    arrowprops=dict(arrowstyle="-", color=col, lw=0.9),
                )

    ax_p.set_title("Conformal Risk Frontier: Unseen Transfer vs. Seen Last Accuracy")
    ax_p.set_xlabel("Unseen-Domain Transfer Accuracy (%)")
    ax_p.set_ylabel("Final Seen-Domain Last Accuracy (%)")
    ax_p.set_xlim(min(tr.min(), 42.0) - 2.5, max(tr.max(), 60.0) + 6.2)
    ax_p.set_ylim(min(la.min(), 74.0) - 1.5, max(la.max(), 83.0) + 2.2)
    ax_p.legend(loc="lower left", fontsize=8.3, frameon=True, framealpha=0.94)

    # Right panel: Stacked O(1) vs O(T) GPU+CPU Latency Breakdown
    r_cpu = latency_payload.get("router_level1_cpu", {})
    s_gpu = latency_payload.get("specialist_gpu", {})
    clip_ms = float(s_gpu.get("clip_vitb16_ms_per_image", 3.51))
    router_ms = float(r_cpu.get("router_per_image_ms_t10", 0.44))
    spec1_ms = float(s_gpu.get("sentry_top1_specialist_suffix_ms_per_image", 2.04))
    spec10_ms = float(s_gpu.get("naive_10_specialist_suffix_ms_per_image", 20.76))
    speedup = float(s_gpu.get("specialist_speedup_o1_vs_o10", spec10_ms / max(spec1_ms, 1e-6)))

    cats = ["SENTRY-VL v2.5\n(Top-1 Sparse, O(1))", "Naive All-Experts\n(10 Specialists, O(T))"]
    x_pos = np.arange(len(cats))
    b_clip = np.array([clip_ms, clip_ms])
    b_rtr = np.array([router_ms, 0.0])
    b_spec = np.array([spec1_ms, spec10_ms])

    ax_l.bar(x_pos, b_clip, width=0.46, color="#7F7F7F", edgecolor="white", label=f"Frozen CLIP ViT-B/16 ({clip_ms:.2f} ms)")
    ax_l.bar(x_pos, b_rtr, width=0.46, bottom=b_clip, color="#E69F00", edgecolor="white", label=f"Level-1 Conformal Gate ({router_ms:.2f} ms)")
    ax_l.bar(x_pos, b_spec, width=0.46, bottom=b_clip + b_rtr, color=[PALETTE["sentry"], PALETTE["naive"]], edgecolor="white", label="MMRL++ Specialist Suffix (GPU)")

    totals = b_clip + b_rtr + b_spec
    for i, tot in enumerate(totals):
        ax_l.text(i, tot + 0.65, f"{tot:.2f} ms/img", ha="center", va="bottom", fontsize=9.8, fontweight="bold")

    ax_l.annotate(
        f"Specialist Suffix:\n{speedup:.2f}x Faster O(1)\n({spec1_ms:.2f} vs {spec10_ms:.2f} ms)",
        xy=(0.24, b_clip[0] + b_rtr[0] + spec1_ms * 0.55),
        xytext=(0.35, totals[1] * 0.60),
        ha="center",
        fontsize=9.0,
        fontweight="bold",
        color=PALETTE["sentry"],
        bbox=dict(boxstyle="round,pad=0.30", fc="#EBF5FB", ec=PALETTE["sentry"], lw=1.4),
        arrowprops=dict(arrowstyle="->", color=PALETTE["sentry"], lw=1.5, connectionstyle="arc3,rad=-0.15"),
    )

    gpu_name = str(s_gpu.get("device", "Tesla T4"))
    ax_l.set_title(f"Inference Latency per Image ({gpu_name}, T=10 Tasks)")
    ax_l.set_xticks(x_pos)
    ax_l.set_xticklabels(cats, fontweight="bold")
    ax_l.set_ylabel("Latency (ms / image, Lower Is Better)")
    ax_l.set_ylim(0, totals.max() * 1.24)
    ax_l.legend(loc="upper left", fontsize=8.3, frameon=True, framealpha=0.94)
    return _save_fig(fig, out_path)


# ---------------------------------------------------------------------------
# Fig 14: Executive 3-Track Visual Scorecard (Supervisor 1-Glance Summary)
# ---------------------------------------------------------------------------


def plot_fig14_executive_3track_scorecard(
    table1_df: pd.DataFrame,
    table2b_df: pd.DataFrame,
    table3_df: pd.DataFrame,
    out_path: Path,
) -> Path:
    """Three side-by-side horizontal visual summaries across Track 1, Track 2, and Track 3."""

    _apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), constrained_layout=True)

    # Panel A: Track 1 X-TAIL-10 Continual Average Accuracy vs Oracle Ceiling (Primary Track-1 Headline Metric)
    ax1 = axes[0]
    t1 = table1_df.set_index("method")
    t1_oracle = float(t1.loc["MMRL++ Oracle", "average_mean"]) if "MMRL++ Oracle" in t1.index else None
    t1_primary = "SENTRY-VL v2.5 (Ours)" if "SENTRY-VL v2.5 (Ours)" in t1.index else "SENTRY-VL v2.4 (Ours)"
    t1_order = [
        m for m in ("MMRL++ Naive Fusion", "Zero-Shot CLIP", "Diagonal Conformal (v1)", "RAIL-Dual", "RAIL-Primal", t1_primary)
        if m in t1.index
    ]
    t1_vals = [float(t1.loc[m, "average_mean"]) for m in t1_order]
    t1_cols = [_method_color(m, i) for i, m in enumerate(t1_order)]
    y1 = np.arange(len(t1_order))
    ax1.barh(y1, t1_vals, height=0.62, color=t1_cols, edgecolor="white", zorder=3)
    if t1_oracle is not None:
        ax1.axvline(t1_oracle, color="#222222", linestyle="--", lw=1.6, zorder=2, label=f"Oracle Ceiling ({t1_oracle:.1f}%)")
    for i, (m, v) in enumerate(zip(t1_order, t1_vals)):
        last_v = float(t1.loc[m, "last_mean"]) if "last_mean" in t1.columns else v
        tag = f"{v:.1f}% (Last {last_v:.1f}%)" if "SENTRY" in m else f"{v:.1f}%"
        ax1.text(
            v + 1.0,
            i,
            tag,
            va="center",
            ha="left",
            fontsize=8.3,
            fontweight="bold" if "SENTRY" in m else "normal",
            zorder=6,
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.92),
        )
    ax1.set_yticks(y1)
    ax1.set_yticklabels([m.replace(" (Ours)", "\n(Ours)") for m in t1_order], fontsize=8.8)
    ax1.set_xlim(0, 106)
    ax1.set_xlabel("X-TAIL-10 Average Accuracy (%)")
    ax1.set_title("Track 1: X-TAIL-10 Continual (1,096 Cls)")
    ax1.legend(loc="lower right", fontsize=8.2, frameon=True, framealpha=0.95)

    # Panel B: Track 2 Unified G-B2N Zero-Oracle HM vs Oracle Ceiling
    ax2 = axes[1]
    t2 = table2b_df.set_index("method")
    t2_oracle = float(t2.loc["MMRL++ Oracle", "hm_mean"]) if "MMRL++ Oracle" in t2.index else None
    t2_order = [
        m for m in ("Zero-Shot CLIP", "Leak-Free Phase-4", "MMRL++ Naive Fusion", "MMRL++ Class-Only", "Calibrated Stacking", "SENTRY-VL LCO (Ours)")
        if m in t2.index
    ]
    t2_vals = [float(t2.loc[m, "hm_mean"]) for m in t2_order]
    t2_cols = [_method_color(m, i) for i, m in enumerate(t2_order)]
    y2 = np.arange(len(t2_order))
    ax2.barh(y2, t2_vals, height=0.62, color=t2_cols, edgecolor="white", zorder=3)
    if t2_oracle is not None:
        ax2.axvline(t2_oracle, color="#222222", linestyle="--", lw=1.6, zorder=2, label=f"Oracle Ceiling ({t2_oracle:.1f}%)")
    for i, (m, v) in enumerate(zip(t2_order, t2_vals)):
        ret_v = float(t2.loc[m, "oracle_retention_pct"]) if "oracle_retention_pct" in t2.columns else (100.0 * v / t2_oracle if t2_oracle else 0.0)
        tag = f"{v:.2f}% ({ret_v:.1f}% Orc.)" if ("SENTRY" in m and t2_oracle) else f"{v:.2f}%"
        ax2.text(
            v + 1.0,
            i,
            tag,
            va="center",
            ha="left",
            fontsize=8.3,
            fontweight="bold" if "SENTRY" in m else "normal",
            zorder=6,
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.92),
        )
    ax2.set_yticks(y2)
    ax2.set_yticklabels([m.replace(" (Ours)", "\n(Ours)") for m in t2_order], fontsize=8.8)
    ax2.set_xlim(0, 112)
    ax2.set_xlabel("Unified Harmonic Mean (HM %)")
    ax2.set_title("Track 2: Unified G-B2N (Zero Oracle)")
    ax2.legend(loc="lower right", fontsize=8.2, frameon=True, framealpha=0.95)

    # Panel C: Track 3 Open-World Clean OOD AUROC (%) + FPR95 Badges
    ax3 = axes[2]
    all_ood = table3_df[table3_df["ood_group"].str.contains("All-OOD", case=False, na=False)].set_index("method")
    t3_order = [
        m for m in (
            "Phase-4 Cosine (Leak-Free)",
            "Zero-Shot Energy",
            "MCM (Ming et al.)",
            "SENTRY-VL Conformal Only",
            "SENTRY-VL Disjunctive",
            "SENTRY-VL Conjunctive (Ours)",
        )
        if m in all_ood.index
    ]
    t3_auroc = [100.0 * float(all_ood.loc[m, "auroc_mean"]) for m in t3_order]
    t3_fpr = [100.0 * float(all_ood.loc[m, "fpr95_mean"]) for m in t3_order]
    t3_cols = [_method_color(m, i) for i, m in enumerate(t3_order)]
    y3 = np.arange(len(t3_order))
    ax3.barh(y3, t3_auroc, height=0.62, color=t3_cols, edgecolor="white")
    for i, (m, auc, fpr) in enumerate(zip(t3_order, t3_auroc, t3_fpr)):
        ax3.text(auc + 1.0, i, f"{auc:.1f}% (FPR {fpr:.1f}%)", va="center", ha="left", fontsize=8.2, fontweight="bold" if "CONJUNCTIVE" in m.upper() else "normal")
    ax3.set_yticks(y3)
    short_t3 = [
        m.replace(" (Leak-Free)", "").replace(" (Ming et al.)", "").replace(" (Ours)", "\n(Ours)").replace("SENTRY-VL ", "SENTRY ")
        for m in t3_order
    ]
    ax3.set_yticklabels(short_t3, fontsize=8.6)
    ax3.set_xlim(0, 134)
    ax3.set_xlabel("All-OOD Detection AUROC (%)")
    ax3.set_title("Track 3: Clean Open-World OOD (5 Sets)")

    version_tag = "v2.5" if "SENTRY-VL v2.5 (Ours)" in t1.index else "v2.4"
    fig.suptitle(f"SENTRY-VL {version_tag} — Complete 3-Track Zero-Oracle Performance Summary", fontsize=13.5, fontweight="bold")
    return _save_fig(fig, out_path)


# ---------------------------------------------------------------------------
# CLI Entrypoint (Stage 5 Local Rendering from Kaggle Results)
# ---------------------------------------------------------------------------


def render_all_from_results_dir(results_dir: Path, output_dir: Path) -> List[Path]:
    results_dir = Path(results_dir)
    output_dir = Path(output_dir)
    created: List[Path] = []
    created.append(plot_fig01_architecture_hierarchy(output_dir / "fig01_architecture_hierarchy.png"))

    csv_dispatch = [
        ("xtail_step_trajectory.csv", plot_fig02_xtail_step_trajectory, "fig02_xtail_step_trajectory.png"),
        ("xtail_per_dataset.csv", plot_fig03_xtail_per_dataset_bars, "fig03_xtail_per_dataset_bars.png"),
        ("xtail_order_stability.csv", plot_fig04_xtail_order_stability, "fig04_xtail_order_stability.png"),
        ("error_decomposition.csv", plot_fig05_error_decomposition, "fig05_error_decomposition.png"),
        ("hijack_vs_tasks.csv", plot_fig06_hijack_vs_tasks_curve, "fig06_hijack_vs_tasks_curve.png"),
        ("coverage_calibration.csv", plot_fig07_conformal_coverage_calibration, "fig07_conformal_coverage_calibration.png"),
        ("gb2n_results.csv", plot_fig09_gb2n_three_panel, "fig09_gb2n_three_panel.png"),
    ]
    for csv_name, fn, png_name in csv_dispatch:
        path = results_dir / csv_name
        if path.exists():
            created.append(fn(pd.read_csv(path), output_dir / png_name))

    cm_path = results_dir / "routing_confusion_matrix.json"
    if cm_path.exists():
        cm = json.loads(cm_path.read_text(encoding="utf-8"))
        created.append(
            plot_fig08_routing_confusion_matrix(
                np.asarray(cm["matrix_pct"]), cm["row_labels"], cm["col_labels"], output_dir / "fig08_routing_confusion_matrix.png"
            )
        )

    ood_path = results_dir / "ood_curves.json"
    if ood_path.exists():
        created.append(plot_fig10_ood_roc_and_pr_curves(json.loads(ood_path.read_text(encoding="utf-8")), output_dir / "fig10_ood_roc_and_pr_curves.png"))

    rc_path = results_dir / "risk_coverage.json"
    if rc_path.exists():
        created.append(plot_fig11_risk_coverage_aurc(json.loads(rc_path.read_text(encoding="utf-8")), output_dir / "fig11_risk_coverage_aurc.png"))

    ab_path, par_path = results_dir / "ablations_11row.csv", results_dir / "memory_pareto.csv"
    if ab_path.exists() and par_path.exists():
        created.append(
            plot_fig12_ablation_and_memory_pareto(
                pd.read_csv(ab_path), pd.read_csv(par_path), output_dir / "fig12_ablation_and_memory_pareto.png"
            )
        )

    alpha_path, lat_path = results_dir / "alpha_sensitivity_pareto.csv", results_dir / "inference_latency.json"
    t1_path = results_dir / "table1_xtail10_summary.csv"
    if alpha_path.exists() and lat_path.exists():
        created.append(
            plot_fig13_alpha_pareto_and_latency(
                pd.read_csv(alpha_path),
                json.loads(lat_path.read_text(encoding="utf-8")),
                pd.read_csv(t1_path) if t1_path.exists() else None,
                output_dir / "fig13_alpha_pareto_and_latency.png",
            )
        )

    t2b_path, t3_path = results_dir / "table2b_gb2n_summary.csv", results_dir / "table3_ood_safety.csv"
    if t1_path.exists() and t2b_path.exists() and t3_path.exists():
        created.append(
            plot_fig14_executive_3track_scorecard(
                pd.read_csv(t1_path),
                pd.read_csv(t2b_path),
                pd.read_csv(t3_path),
                output_dir / "fig14_executive_3track_scorecard.png",
            )
        )
    return created


def main() -> None:
    parser = argparse.ArgumentParser(description="Render SENTRY-VL v2.3 publication figures.")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/figures"))
    args = parser.parse_args()
    created = render_all_from_results_dir(args.results_dir, args.output_dir)
    for p in created:
        print(f"Rendered: {p}")


if __name__ == "__main__":
    main()
