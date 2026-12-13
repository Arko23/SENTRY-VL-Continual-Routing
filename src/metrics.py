"""Publication metrics, error decomposition, and paired bootstrap CIs (v2.3)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Sequence, Tuple

import numpy as np


def harmonic_mean(a: float, b: float) -> float:
    return (2.0 * a * b / (a + b)) if (a + b) > 0 else 0.0


def compute_xtail_metrics(accuracy_matrix: np.ndarray) -> Dict[str, float]:
    """Compute official X-TAIL Transfer, Average, and Last from [T, T] accuracy matrix.

    ``accuracy_matrix[step, task]`` is accuracy (%) on ``task`` evaluated right
    after training sequential ``step`` (0-indexed).
    - ``Transfer``: mean accuracy on unseen future tasks (task > step) averaged over tasks 1..T-1.
    - ``Average``: mean of the full [T, T] matrix (official RAIL / MTIL / X-TAIL definition).
    - ``Last``: mean accuracy across all T tasks at final step T-1.
    - ``HM(Transfer, Last)``: secondary seen/unseen balance summary.
    """

    mat = np.asarray(accuracy_matrix, dtype=np.float64)
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1] or mat.shape[0] < 2:
        raise ValueError(f"accuracy_matrix must be square [T, T] with T>=2, got {mat.shape}")

    t_count = mat.shape[0]
    # Per-task transfer average over steps before that task is learned
    per_task_transfer = [float(mat[:j, j].mean()) for j in range(1, t_count)]
    transfer = float(np.mean(per_task_transfer))
    average = float(mat.mean())
    last = float(mat[-1].mean())
    return {
        "transfer": transfer,
        "average": average,
        "last": last,
        "hm_transfer_last": harmonic_mean(transfer, last),
    }


def decompose_routing_errors(
    *,
    true_global_labels: np.ndarray,
    pred_global_labels: np.ndarray,
    true_domain_ids: np.ndarray,
    selected_expert_ids: np.ndarray,
    seen_domain_mask: np.ndarray,
) -> Dict[str, float]:
    """Decompose total classification error into exact disjoint diagnostic buckets (%).

    - ``specialist_error``: seen-domain sample routed to its TRUE specialist, yet wrong class.
    - ``domain_misrouting_error``: seen-domain sample routed to WRONG specialist or falsely deferred.
    - ``false_hijack_error``: unseen-domain sample erroneously claimed by a seen specialist & wrong.
    - ``clip_zero_shot_error``: unseen-domain sample properly deferred to CLIP, yet wrong class.
    """

    y_true = np.asarray(true_global_labels).ravel()
    y_pred = np.asarray(pred_global_labels).ravel()
    dom_true = np.asarray(true_domain_ids).ravel()
    exp_sel = np.asarray(selected_expert_ids).ravel()
    is_seen = np.asarray(seen_domain_mask, dtype=bool).ravel()

    n = y_true.size
    if not (y_pred.size == dom_true.size == exp_sel.size == is_seen.size == n) or n == 0:
        raise ValueError("all arrays must be non-empty with identical length")

    wrong = y_true != y_pred
    seen_correct_route = is_seen & (exp_sel == dom_true)
    seen_wrong_route = is_seen & (exp_sel != dom_true)
    unseen_hijacked = (~is_seen) & (exp_sel >= 0)
    unseen_deferred = (~is_seen) & (exp_sel < 0)

    total_err = 100.0 * float(wrong.mean())
    spec_err = 100.0 * float((wrong & seen_correct_route).mean())
    misroute_err = 100.0 * float((wrong & seen_wrong_route).mean())
    hijack_err = 100.0 * float((wrong & unseen_hijacked).mean())
    zs_err = 100.0 * float((wrong & unseen_deferred).mean())

    hijack_rate = 100.0 * float(unseen_hijacked.sum() / max(1, (~is_seen).sum()))
    in_domain_retention = 100.0 * float((is_seen & (exp_sel >= 0)).sum() / max(1, is_seen.sum()))

    return {
        "total_error_pct": total_err,
        "specialist_error_pct": spec_err,
        "domain_misrouting_error_pct": misroute_err,
        "false_hijack_error_pct": hijack_err,
        "clip_zero_shot_error_pct": zs_err,
        "unseen_hijack_rate_pct": hijack_rate,
        "in_domain_retention_pct": in_domain_retention,
    }


@dataclass(frozen=True)
class BootstrapCI:
    mean_diff: float
    ci_low: float
    ci_high: float
    p_value_two_sided: float


def paired_bootstrap_ci(
    method_a_correct: np.ndarray,
    method_b_correct: np.ndarray,
    *,
    num_resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> BootstrapCI:
    """Compute paired bootstrap 95% CI for accuracy difference (method_a - method_b) in %."""

    a = np.asarray(method_a_correct, dtype=np.float64).ravel()
    b = np.asarray(method_b_correct, dtype=np.float64).ravel()
    if a.size != b.size or a.size == 0:
        raise ValueError("method_a_correct and method_b_correct must have equal non-zero length")

    diff = 100.0 * (a - b)
    n = diff.size
    rng = np.random.default_rng(seed)
    boot_means = np.empty(num_resamples, dtype=np.float64)
    # Chunk bootstrap index generation so peak RAM stays < 64 MB even for N > 250k
    chunk_size = max(1, min(num_resamples, int(4_000_000 // max(1, n))))
    for start in range(0, num_resamples, chunk_size):
        end = min(start + chunk_size, num_resamples)
        idx = rng.integers(0, n, size=(end - start, n))
        boot_means[start:end] = diff[idx].mean(axis=1)

    ci_low = float(np.quantile(boot_means, alpha / 2.0))
    ci_high = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    mean_diff = float(diff.mean())
    p_le = float((boot_means <= 0.0).mean())
    p_ge = float((boot_means >= 0.0).mean())
    p_two = min(1.0, 2.0 * min(p_le, p_ge))
    return BootstrapCI(mean_diff=mean_diff, ci_low=ci_low, ci_high=ci_high, p_value_two_sided=p_two)


def compute_gb2n_metrics(
    targets: np.ndarray,
    predictions: np.ndarray,
    base_class_ids: Sequence[int],
    *,
    oracle_hm: float | None = None,
) -> Dict[str, float]:
    """Compute Base acc, Novel acc, HM, and optional Oracle Retention (%) on unified stream."""

    y = np.asarray(targets).ravel()
    p = np.asarray(predictions).ravel()
    base_set = set(int(c) for c in base_class_ids)
    is_base = np.array([int(t) in base_set for t in y], dtype=bool)
    is_novel = ~is_base

    base_acc = 100.0 * float((p[is_base] == y[is_base]).mean()) if is_base.any() else 0.0
    novel_acc = 100.0 * float((p[is_novel] == y[is_novel]).mean()) if is_novel.any() else 0.0
    hm = harmonic_mean(base_acc, novel_acc)
    out = {"base_acc": base_acc, "novel_acc": novel_acc, "hm": hm}
    if oracle_hm is not None and oracle_hm > 0:
        out["oracle_retention_pct"] = 100.0 * hm / oracle_hm
    return out
