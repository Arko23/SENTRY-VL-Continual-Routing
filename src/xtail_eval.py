"""Complete Track-1 X-TAIL-10 multi-order evaluation engine for SENTRY-VL v2.4.

Evaluates all canonical Table-1 continual VLM methods across all 4 X-TAIL-10
task orders and all seeds using frozen CLIP ViT-B/16 features (for routing,
Zero-Shot CLIP, and RAIL) plus real official MMRL++ specialist logits:
  1. Zero-Shot CLIP (union vocabulary)
  2. RAIL-Primal (NeurIPS 2024, chunked Woodbury float64)
  3. RAIL-Dual (NeurIPS 2024, RFF chunked Woodbury float64)
  4. MMRL++ Naive Uniform Fusion (no router, no CLIP deferral)
  5. MMRL++ + NCM Routing (nearest class centroid, no deferral)
  6. MMRL++ + Raw Energy Routing (uncalibrated Helmholtz free energy, no deferral)
  7. MMRL++ + Diagonal Conformal (v1 4-fold cross-fit + hard CLIP deferral)
  8. SENTRY-VL v2.4 (Hard Deferral) — Exact-LOO Inv-Wishart + View-2 CLIP-Ridge (beta=0.50)
  9. SENTRY-VL v2.4 (Ours) — Exact-LOO Multi-View + Boundary-Smooth CLIP Deferral
 10. MMRL++ Oracle (Task-ID Upper Bound)

Also records the Neyman-Pearson synthetic-negative ablation hijack curve
(``SENTRY-VL NP (Ablation)``) and emits every CSV/JSON consumed by
``src/plotting.py`` (Figs 02, 03, 04, 05, 06, 08) plus Table-1 summary,
stratified paired bootstrap 95% CIs (B=2000), and persistent memory stats.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .datasets_registry import (
    XTAIL10_DATASETS,
    XTAIL10_ORDERS,
    UnionVocabulary,
    sample_few_shot_indices,
)
from .metrics import (
    BootstrapCI,
    compute_xtail_metrics,
    decompose_routing_errors,
    harmonic_mean,
)
from .rail_baseline import AnalyticRAILModel, RAILConfig
from .selective_routing import (
    DEFAULT_LOGIT_SCALE,
    CalibratedSelectiveRouter,
    ExpertSignature,
    RoutingOutput,
    _retain_top_k_candidates,
    crossfit_expert_signature,
    fuse_expert_probabilities,
)


# CLIP ViT-B/16 native temperature (matches official MMRL++ logits = 100 * cos)
CLIP_NATIVE_LOGIT_SCALE = 100.0


def stratified_paired_bootstrap_ci(
    correct_a_by_group: Mapping[str, np.ndarray],
    correct_b_by_group: Mapping[str, np.ndarray],
    *,
    num_resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> BootstrapCI:
    """Dataset-stratified paired bootstrap 95% CI for macro-average accuracy diff (%).

    Resamples within each dataset independently so ``mean_diff`` matches the exact
    macro-averaged X-TAIL difference (each dataset weighted equally 1/T).
    """

    groups = sorted(correct_a_by_group.keys())
    if not groups or set(correct_b_by_group.keys()) != set(groups):
        raise ValueError("correct_a_by_group and correct_b_by_group must share non-empty keys")

    rng = np.random.default_rng(seed)
    boot_totals = np.zeros(num_resamples, dtype=np.float64)
    point_diffs: List[float] = []

    for g in groups:
        a = np.asarray(correct_a_by_group[g], dtype=np.float64).ravel()
        b = np.asarray(correct_b_by_group[g], dtype=np.float64).ravel()
        if a.size != b.size or a.size == 0:
            raise ValueError(f"group '{g}' mismatched or empty correctness arrays")
        diff = 100.0 * (a - b)
        point_diffs.append(float(diff.mean()))

        n = diff.size
        chunk_size = max(1, min(num_resamples, int(4_000_000 // max(1, n))))
        g_boot = np.empty(num_resamples, dtype=np.float64)
        for start in range(0, num_resamples, chunk_size):
            end = min(start + chunk_size, num_resamples)
            idx = rng.integers(0, n, size=(end - start, n))
            g_boot[start:end] = diff[idx].mean(axis=1)
        boot_totals += g_boot

    boot_means = boot_totals / float(len(groups))
    mean_diff = float(np.mean(point_diffs))
    ci_low = float(np.quantile(boot_means, alpha / 2.0))
    ci_high = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    p_le = float((boot_means <= 0.0).mean())
    p_ge = float((boot_means >= 0.0).mean())
    p_two = min(1.0, 2.0 * min(p_le, p_ge))
    return BootstrapCI(
        mean_diff=mean_diff,
        ci_low=ci_low,
        ci_high=ci_high,
        p_value_two_sided=p_two,
    )


def _route_from_precomputed(
    seen_names: Sequence[str],
    p_by_expert: Mapping[str, torch.Tensor],
    nc_by_expert: Mapping[str, torch.Tensor],
    *,
    alpha: float,
    top_k: int,
    rank_by_expert: Optional[Mapping[str, torch.Tensor]] = None,
) -> RoutingOutput:
    """Exact bitwise-equivalent routing over precomputed per-expert (p, nonconformity[, rank])."""

    p_values = torch.stack([p_by_expert[n] for n in seen_names], dim=1)
    nonconformity = torch.stack([nc_by_expert[n] for n in seen_names], dim=1)
    candidate_mask = p_values >= alpha
    if rank_by_expert is not None:
        continuous_rank = torch.stack([rank_by_expert[n] for n in seen_names], dim=1)
        rank_scale = DEFAULT_LOGIT_SCALE
    else:
        continuous_rank = -nonconformity
        rank_scale = 1.0
    candidate_mask = _retain_top_k_candidates(candidate_mask, continuous_rank, top_k)

    accepted = candidate_mask.any(dim=1)
    masked_ranking = continuous_rank.masked_fill(~candidate_mask, float("-inf"))
    weights = torch.zeros_like(masked_ranking)
    if accepted.any():
        weights[accepted] = F.softmax(rank_scale * masked_ranking[accepted], dim=1)
    selected_expert = masked_ranking.argmax(dim=1)
    selected_expert = torch.where(
        accepted, selected_expert, torch.full_like(selected_expert, -1)
    )
    return RoutingOutput(
        expert_names=tuple(seen_names),
        p_values=p_values,
        candidate_mask=candidate_mask,
        weights=weights,
        selected_expert=selected_expert,
        accepted=accepted,
        nonconformity=nonconformity,
        alpha=float(alpha),
        ranking_scores=continuous_rank,
    )


def _scatter_selected_specialist_predictions(
    selected_expert: torch.Tensor,
    seen_names: Sequence[str],
    exp_logits: Mapping[str, torch.Tensor],
    exp_cids: Mapping[str, torch.Tensor],
) -> torch.Tensor:
    """Map argmax predictions of each sample's chosen specialist to global class IDs."""

    n = int(selected_expert.shape[0])
    preds = torch.zeros(n, dtype=torch.long)
    for idx, name in enumerate(seen_names):
        mask = selected_expert == idx
        if mask.any():
            local_pred = exp_logits[name][mask].float().argmax(dim=-1)
            preds[mask] = exp_cids[name][local_pred]
    return preds


def _naive_uniform_fusion_predictions(
    seen_names: Sequence[str],
    exp_logits: Mapping[str, torch.Tensor],
    exp_cids: Mapping[str, torch.Tensor],
    num_global_classes: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Uniform average of softmax probabilities across all seen specialists (no deferral)."""

    first = exp_logits[seen_names[0]]
    n = int(first.shape[0])
    t_seen = len(seen_names)
    probs = torch.zeros((n, num_global_classes), dtype=torch.float32)
    best_conf = torch.full((n,), -1.0, dtype=torch.float32)
    best_exp = torch.zeros(n, dtype=torch.long)

    w = 1.0 / float(t_seen)
    for idx, name in enumerate(seen_names):
        p = F.softmax(exp_logits[name].float(), dim=-1)
        p_max = p.max(dim=-1).values
        better = p_max > best_conf
        best_conf = torch.where(better, p_max, best_conf)
        best_exp = torch.where(better, torch.full_like(best_exp, idx), best_exp)

        cids = exp_cids[name].long().unsqueeze(0).expand(n, -1)
        probs.scatter_add_(1, cids, w * p)
    return probs.argmax(dim=-1), best_exp


def _build_step_trajectory_rows(
    acc_mats_by_seed: Sequence[np.ndarray],
    method_name: str,
) -> List[Dict[str, Any]]:
    """Build Fig 02 step-trajectory rows (Average, Transfer, Last-so-far) over steps 1..T."""

    mats = [np.asarray(m, dtype=np.float64) for m in acc_mats_by_seed]
    t_count = mats[0].shape[0]
    rows: List[Dict[str, Any]] = []
    for step in range(t_count):
        avg_vals = [float(m[step, :].mean()) for m in mats]
        seen_vals = [float(m[step, : step + 1].mean()) for m in mats]
        rows.append(
            {
                "method": method_name,
                "step": step + 1,
                "metric": "Average",
                "mean": float(np.mean(avg_vals)),
                "std": float(np.std(avg_vals, ddof=0)),
            }
        )
        rows.append(
            {
                "method": method_name,
                "step": step + 1,
                "metric": "Last",
                "mean": float(np.mean(seen_vals)),
                "std": float(np.std(seen_vals, ddof=0)),
            }
        )
        if step < t_count - 1:
            tr_vals = [float(m[step, step + 1 :].mean()) for m in mats]
            rows.append(
                {
                    "method": method_name,
                    "step": step + 1,
                    "metric": "Transfer",
                    "mean": float(np.mean(tr_vals)),
                    "std": float(np.std(tr_vals, ddof=0)),
                }
            )
    return rows


def run_xtail10_full_benchmark(
    *,
    id_caches: Mapping[str, Mapping[str, Any]],
    specialist_logits: Mapping[int, Mapping[str, Mapping[str, torch.Tensor]]],
    union_text_features: torch.Tensor,
    vocab: UnionVocabulary,
    seeds: Sequence[int] = (1, 2, 3),
    task_orders: Optional[Mapping[str, Sequence[str]]] = None,
    router_cfg: Optional[Mapping[str, Any]] = None,
    shots: int = 16,
    bootstrap_resamples: int = 2000,
    rail_hidden_dim: int = 8192,
    rail_device: str = "cpu",
    mmrlpp_param_stats: Optional[Mapping[str, Any]] = None,
    output_dir: Optional[Path] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Run complete Track-1 X-TAIL-10 evaluation across all orders, seeds, and methods."""

    orders = dict(task_orders) if task_orders is not None else dict(XTAIL10_ORDERS)
    canonical_datasets = tuple(
        d for d in XTAIL10_DATASETS if d in id_caches
    )
    if not canonical_datasets:
        canonical_datasets = tuple(id_caches.keys())

    r_cfg = dict(router_cfg or {})
    alpha = float(r_cfg.get("alpha", 0.05))
    top_k = int(r_cfg.get("top_k", 1))
    cov_mode = str(r_cfg.get("covariance_mode", "inv_wishart_full"))
    kappa = float(r_cfg.get("kappa", 0.50))
    kappa_df = float(r_cfg.get("kappa_df", 10.0))
    low_rank = int(r_cfg.get("low_rank", 64))
    use_view2 = bool(r_cfg.get("use_view2", True))
    ridge_lambda = float(r_cfg.get("ridge_lambda", 10.0))
    view2_logit_scale = float(r_cfg.get("logit_scale", 25.0))
    fixed_beta = float(r_cfg.get("beta", 0.50))
    tie_breaker = str(r_cfg.get("tie_breaker", "ncm_cosine"))
    vocab_semantic_scale = float(r_cfg.get("vocab_semantic_scale", 2.0))

    n_global = len(vocab.global_class_names)
    union_text_norm = F.normalize(union_text_features.detach().float().cpu(), dim=-1)
    primary_order_name = next(iter(orders.keys()))

    # Precompute frozen CLIP zero-shot predictions & union logits per dataset (order/seed-invariant)
    gt_global: Dict[str, torch.Tensor] = {}
    clip_union_logits: Dict[str, torch.Tensor] = {}
    clip_zs_preds: Dict[str, torch.Tensor] = {}
    test_feats_norm: Dict[str, torch.Tensor] = {}
    for ds in canonical_datasets:
        ec = id_caches[ds]
        feats = F.normalize(ec["test_features"].float().cpu(), dim=-1)
        test_feats_norm[ds] = feats
        gt_global[ds] = vocab.local_to_global[ds][ec["test_labels"].long().cpu()]
        logits_u = CLIP_NATIVE_LOGIT_SCALE * (feats @ union_text_norm.T)
        clip_union_logits[ds] = logits_u
        clip_zs_preds[ds] = logits_u.argmax(dim=-1)

    method_names = [
        "Zero-Shot CLIP",
        "RAIL-Primal",
        "RAIL-Dual",
        "MMRL++ Naive Fusion",
        "MMRL++ + NCM",
        "MMRL++ + Raw Energy",
        "Diagonal Conformal (v1)",
        "SENTRY-VL Hard",
        "SENTRY-VL Top-2",
        "SENTRY-VL v2.4 (Ours)",
        "SENTRY-VL v2.5 (Ours)",
        "MMRL++ Oracle",
    ]

    # Containers: mats[order][method][seed] -> [T, T] accuracy matrix
    acc_mats: Dict[str, Dict[str, List[np.ndarray]]] = {
        o: {m: [] for m in method_names} for o in orders
    }
    # Final-step per-dataset accuracies across seeds (order-invariant for all methods except RAIL tiny numerical drift)
    final_per_ds: Dict[str, Dict[str, List[float]]] = {
        m: {ds: [] for ds in canonical_datasets} for m in method_names
    }
    # Bootstrap correctness arrays on primary order across seeds
    boot_last_correct: Dict[str, Dict[str, List[np.ndarray]]] = {
        m: {ds: [] for ds in canonical_datasets} for m in method_names
    }
    boot_transfer_correct: Dict[str, Dict[str, List[np.ndarray]]] = {
        m: {ds: [] for ds in canonical_datasets} for m in method_names
    }
    # Error decomposition accumulators on primary order (steps 1..T-1 pooled, plus mid-step snapshot)
    err_decomp_methods = [
        "MMRL++ Naive Fusion",
        "MMRL++ + NCM",
        "MMRL++ + Raw Energy",
        "Diagonal Conformal (v1)",
        "SENTRY-VL Hard",
        "SENTRY-VL v2.4 (Ours)",
        "SENTRY-VL v2.5 (Ours)",
    ]
    err_decomp_records: Dict[str, List[Dict[str, float]]] = {m: [] for m in err_decomp_methods}
    err_decomp_mid_records: Dict[str, List[Dict[str, float]]] = {m: [] for m in err_decomp_methods}

    # Hijack-vs-tasks records across orders & seeds
    hijack_records: List[Dict[str, Any]] = []

    # Routing confusion matrix accumulator at final step t=T for SENTRY-VL v2.4 (Ours)
    cm_counts = np.zeros((len(canonical_datasets), len(canonical_datasets) + 1), dtype=np.float64)

    # Persistent memory trackers (measured on first seed)
    memory_summary: Dict[str, Any] = {}

    for seed_idx, seed in enumerate(seeds):
        if verbose:
            print(f"\n[X-TAIL EVAL] Fitting signatures & running all orders for seed={seed} ...")

        # 1. Sample 16-shot support per dataset & fit order-invariant signatures ONCE per seed
        sup_idx_map: Dict[str, List[int]] = {}
        sentry_sigs: Dict[str, ExpertSignature] = {}
        diag_sigs: Dict[str, ExpertSignature] = {}
        ncm_max_cos: Dict[str, Dict[str, torch.Tensor]] = {}
        energy_neg: Dict[str, Dict[str, torch.Tensor]] = {}

        sentry_p: Dict[str, Dict[str, torch.Tensor]] = {ds: {} for ds in canonical_datasets}
        sentry_nc: Dict[str, Dict[str, torch.Tensor]] = {ds: {} for ds in canonical_datasets}
        diag_p: Dict[str, Dict[str, torch.Tensor]] = {ds: {} for ds in canonical_datasets}
        diag_nc: Dict[str, Dict[str, torch.Tensor]] = {ds: {} for ds in canonical_datasets}

        low_rank_bytes = 0
        for ds in canonical_datasets:
            c = id_caches[ds]
            idx = sample_few_shot_indices(
                c["train_labels"].tolist(), shots_per_class=shots, seed=seed
            )
            sup_idx_map[ds] = idx
            sup_f = F.normalize(c["train_features"][idx].float().cpu(), dim=-1)
            sup_y = c["train_labels"][idx].long().cpu()
            w_text = F.normalize(c["text_features"].float().cpu(), dim=-1)

            sig_s = ExpertSignature.fit_exact_loo(
                ds,
                sup_f,
                sup_y,
                class_text_features=w_text,
                covariance_mode=cov_mode,  # type: ignore[arg-type]
                use_view2=use_view2,
                kappa=kappa,
                kappa_df=kappa_df,
                low_rank=low_rank,
                ridge_lambda=ridge_lambda,
                logit_scale=view2_logit_scale,
                beta=fixed_beta,
            )
            sentry_sigs[ds] = sig_s
            diag_sigs[ds] = crossfit_expert_signature(ds, sup_f, sup_y, num_folds=4, seed=seed)

            if seed_idx == 0:
                sig_lr = ExpertSignature.fit_exact_loo(
                    ds,
                    sup_f,
                    sup_y,
                    class_text_features=w_text,
                    covariance_mode="low_rank",
                    use_view2=use_view2,
                    kappa=kappa,
                    kappa_df=kappa_df,
                    low_rank=low_rank,
                    ridge_lambda=ridge_lambda,
                    logit_scale=view2_logit_scale,
                    beta=fixed_beta,
                )
                low_rank_bytes += sig_lr.persistent_memory_bytes(fp16=True)

            # Precompute NCM class centroids (L2-normalized)
            class_mus = F.normalize(sig_s.class_centroids.float(), dim=-1)
            ncm_max_cos[ds] = {}
            energy_neg[ds] = {}

            for eval_ds in canonical_datasets:
                tf = test_feats_norm[eval_ds]
                sentry_p[ds][eval_ds] = sig_s.conformal_p_value(tf)
                sentry_nc[ds][eval_ds] = sig_s.nonconformity(tf)
                diag_p[ds][eval_ds] = diag_sigs[ds].conformal_p_value(tf)
                diag_nc[ds][eval_ds] = diag_sigs[ds].nonconformity(tf)
                ncm_max_cos[ds][eval_ds] = (tf @ class_mus.T).max(dim=-1).values
                # Negative free energy = logsumexp(logits) -> higher = more confident
                spec_l = specialist_logits[seed][ds][eval_ds].float()
                energy_neg[ds][eval_ds] = torch.logsumexp(spec_l, dim=-1)

        if seed_idx == 0:
            full_bytes = sum(s.persistent_memory_bytes(fp16=True) for s in sentry_sigs.values())
            diag_bytes = sum(s.persistent_memory_bytes(fp16=True) for s in diag_sigs.values())
            n_ds = len(canonical_datasets)
            memory_summary["sentry_inv_wishart_total_mb_fp16"] = round(full_bytes / 1048576.0, 4)
            memory_summary["sentry_inv_wishart_per_task_mb_fp16"] = round(full_bytes / (1048576.0 * n_ds), 4)
            memory_summary["sentry_low_rank_total_mb_fp16"] = round(low_rank_bytes / 1048576.0, 4)
            memory_summary["sentry_low_rank_per_task_mb_fp16"] = round(low_rank_bytes / (1048576.0 * n_ds), 4)
            memory_summary["sentry_diagonal_total_mb_fp16"] = round(diag_bytes / 1048576.0, 4)
            memory_summary["sentry_diagonal_per_task_mb_fp16"] = round(diag_bytes / (1048576.0 * n_ds), 4)
            if mmrlpp_param_stats is not None:
                memory_summary["mmrlpp_specialist"] = dict(mmrlpp_param_stats)

        # Update final-step routing confusion matrix for SENTRY-VL v2.5 (canonical order, order-invariant!)
        for r_idx, eval_ds in enumerate(canonical_datasets):
            rank_final = (
                {n: ncm_max_cos[n][eval_ds] for n in canonical_datasets}
                if tie_breaker == "ncm_cosine"
                else None
            )
            routing_final = _route_from_precomputed(
                canonical_datasets,
                {n: sentry_p[n][eval_ds] for n in canonical_datasets},
                {n: sentry_nc[n][eval_ds] for n in canonical_datasets},
                alpha=alpha,
                top_k=top_k,
                rank_by_expert=rank_final,
            )
            fused_final = fuse_expert_probabilities(
                routing_final,
                {n: specialist_logits[seed][n][eval_ds] for n in canonical_datasets},
                {n: vocab.local_to_global[n] for n in canonical_datasets},
                n_global,
                fallback_logits=clip_union_logits[eval_ds],
                mode="defer_to_clip",
                deferral_mode="vocab_aware_smooth",
                vocab_semantic_scale=vocab_semantic_scale,
            )
            rank_mat_final = (
                routing_final.ranking_scores
                if routing_final.ranking_scores is not None
                else -routing_final.nonconformity
            )
            top1_final = torch.where(
                routing_final.accepted,
                routing_final.selected_expert.clamp_min(0),
                rank_mat_final.argmax(dim=1),
            )
            sel = torch.where(
                fused_final.deferred_to_clip,
                torch.full_like(top1_final, -1),
                top1_final,
            ).numpy()
            for c_idx in range(len(canonical_datasets)):
                cm_counts[r_idx, c_idx] += float((sel == c_idx).sum())
            cm_counts[r_idx, len(canonical_datasets)] += float((sel < 0).sum())

        # 2. Evaluate EVERY canonical task order for this seed
        for order_name, raw_order in orders.items():
            task_order = [d for d in raw_order if d in id_caches]
            t_count = len(task_order)
            is_primary = order_name == primary_order_name

            order_mats = {m: np.zeros((t_count, t_count), dtype=np.float64) for m in method_names}

            # Initialize sequential models that genuinely depend on task order: RAIL-Primal, RAIL-Dual, NP ablation
            rail_primal = AnalyticRAILModel(
                int(union_text_norm.shape[1]),
                n_global,
                RAILConfig(
                    variant="primal",
                    hidden_dim=rail_hidden_dim,
                    ridge_gamma=1.0,
                    fusion_alpha=0.8,
                    logit_scale=CLIP_NATIVE_LOGIT_SCALE,
                    seed=seed,
                    device=rail_device,
                ),
            )
            rail_dual = AnalyticRAILModel(
                int(union_text_norm.shape[1]),
                n_global,
                RAILConfig(
                    variant="dual",
                    hidden_dim=rail_hidden_dim,
                    ridge_gamma=1.0,
                    fusion_alpha=0.8,
                    logit_scale=CLIP_NATIVE_LOGIT_SCALE,
                    seed=seed,
                    device=rail_device,
                ),
            )
            np_router = CalibratedSelectiveRouter(
                alpha=alpha, top_k=top_k, fusion_mode="neyman_pearson", seed=seed
            )

            if seed_idx == 0 and is_primary:
                n_ds = len(canonical_datasets)
                rp_mb = rail_primal.persistent_memory_bytes(fp16=True) / 1048576.0
                rd_mb = rail_dual.persistent_memory_bytes(fp16=True) / 1048576.0
                memory_summary["rail_primal_total_mb_fp16"] = round(rp_mb, 4)
                memory_summary["rail_primal_per_task_mb_fp16"] = round(rp_mb / n_ds, 4)
                memory_summary["rail_dual_total_mb_fp16"] = round(rd_mb, 4)
                memory_summary["rail_dual_per_task_mb_fp16"] = round(rd_mb / n_ds, 4)

            # Error decomposition pooled buffers across steps t=0..T-2 (where seen & unseen coexist)
            ed_buf: Dict[str, Dict[str, List[np.ndarray]]] = {
                m: {"y": [], "p": [], "dom": [], "sel": [], "seen": []}
                for m in err_decomp_methods
            }
            mid_step = max(0, (t_count // 2) - 1)
            ed_mid_buf: Dict[str, Dict[str, List[np.ndarray]]] = {
                m: {"y": [], "p": [], "dom": [], "sel": [], "seen": []}
                for m in err_decomp_methods
            }

            seen_names: List[str] = []
            for step, ds in enumerate(task_order):
                c = id_caches[ds]
                idx = sup_idx_map[ds]
                sup_f = F.normalize(c["train_features"][idx].float().cpu(), dim=-1)
                sup_y = c["train_labels"][idx].long().cpu()
                sup_global_y = vocab.local_to_global[ds][sup_y]
                w_text = F.normalize(c["text_features"].float().cpu(), dim=-1)

                rail_primal.update_task(sup_f, sup_global_y)
                rail_dual.update_task(sup_f, sup_global_y)
                np_router.fit_exact_loo_expert(
                    ds,
                    sup_f,
                    sup_y,
                    class_text_features=w_text,
                    covariance_mode=cov_mode,  # type: ignore[arg-type]
                    use_view2=use_view2,
                    kappa=kappa,
                    kappa_df=kappa_df,
                    low_rank=low_rank,
                    ridge_lambda=ridge_lambda,
                    logit_scale=view2_logit_scale,
                )
                seen_names.append(ds)

                hijack_counts = {
                    "MMRL++ + NCM": [0, 0],
                    "MMRL++ + Raw Energy": [0, 0],
                    "Diagonal Conformal (v1)": [0, 0],
                    "SENTRY-VL NP (Ablation)": [0, 0],
                    "SENTRY-VL v2.4 (Ours)": [0, 0],
                    "SENTRY-VL v2.5 (Ours)": [0, 0],
                }

                for eval_idx, eval_ds in enumerate(task_order):
                    gt = gt_global[eval_ds]
                    n_eval = int(gt.numel())
                    zs_pred = clip_zs_preds[eval_ds]
                    fallback_u = clip_union_logits[eval_ds]
                    exp_logits = {n: specialist_logits[seed][n][eval_ds] for n in seen_names}
                    exp_cids = {n: vocab.local_to_global[n] for n in seen_names}
                    is_seen_task = eval_idx <= step

                    # 1. Zero-Shot CLIP
                    zs_ok = (zs_pred == gt).numpy().astype(np.float64)
                    order_mats["Zero-Shot CLIP"][step, eval_idx] = 100.0 * float(zs_ok.mean())

                    # 2 & 3. RAIL-Primal & RAIL-Dual
                    rp_pred = rail_primal.predict_probabilities(
                        test_feats_norm[eval_ds], union_text_norm
                    ).argmax(dim=-1)
                    rd_pred = rail_dual.predict_probabilities(
                        test_feats_norm[eval_ds], union_text_norm
                    ).argmax(dim=-1)
                    rp_ok = (rp_pred == gt).numpy().astype(np.float64)
                    rd_ok = (rd_pred == gt).numpy().astype(np.float64)
                    order_mats["RAIL-Primal"][step, eval_idx] = 100.0 * float(rp_ok.mean())
                    order_mats["RAIL-Dual"][step, eval_idx] = 100.0 * float(rd_ok.mean())

                    # 4. MMRL++ Naive Uniform Fusion
                    naive_pred, naive_sel = _naive_uniform_fusion_predictions(
                        seen_names, exp_logits, exp_cids, n_global
                    )
                    naive_ok = (naive_pred == gt).numpy().astype(np.float64)
                    order_mats["MMRL++ Naive Fusion"][step, eval_idx] = 100.0 * float(naive_ok.mean())

                    # 5. MMRL++ + NCM Routing (no deferral)
                    ncm_scores = torch.stack([ncm_max_cos[n][eval_ds] for n in seen_names], dim=1)
                    ncm_sel = ncm_scores.argmax(dim=1)
                    ncm_pred = _scatter_selected_specialist_predictions(
                        ncm_sel, seen_names, exp_logits, exp_cids
                    )
                    ncm_ok = (ncm_pred == gt).numpy().astype(np.float64)
                    order_mats["MMRL++ + NCM"][step, eval_idx] = 100.0 * float(ncm_ok.mean())

                    # 6. MMRL++ + Raw Energy Routing (no deferral)
                    eng_scores = torch.stack([energy_neg[n][eval_ds] for n in seen_names], dim=1)
                    eng_sel = eng_scores.argmax(dim=1)
                    eng_pred = _scatter_selected_specialist_predictions(
                        eng_sel, seen_names, exp_logits, exp_cids
                    )
                    eng_ok = (eng_pred == gt).numpy().astype(np.float64)
                    order_mats["MMRL++ + Raw Energy"][step, eval_idx] = 100.0 * float(eng_ok.mean())

                    # 7. Diagonal Conformal (v1)
                    diag_routing = _route_from_precomputed(
                        seen_names,
                        {n: diag_p[n][eval_ds] for n in seen_names},
                        {n: diag_nc[n][eval_ds] for n in seen_names},
                        alpha=alpha,
                        top_k=top_k,
                    )
                    diag_fused = fuse_expert_probabilities(
                        diag_routing,
                        exp_logits,
                        exp_cids,
                        n_global,
                        fallback_logits=fallback_u,
                        mode="defer_to_clip",
                        deferral_mode="hard",
                    )
                    diag_ok = (diag_fused.predicted_class == gt).numpy().astype(np.float64)
                    order_mats["Diagonal Conformal (v1)"][step, eval_idx] = 100.0 * float(diag_ok.mean())

                    # 8, 9 & 10. SENTRY-VL v2.4 (Hard Deferral, Top-2 Smooth Ablation, Primary Top-1 Ours)
                    sentry_routing = _route_from_precomputed(
                        seen_names,
                        {n: sentry_p[n][eval_ds] for n in seen_names},
                        {n: sentry_nc[n][eval_ds] for n in seen_names},
                        alpha=alpha,
                        top_k=top_k,
                    )
                    sentry_top2_routing = _route_from_precomputed(
                        seen_names,
                        {n: sentry_p[n][eval_ds] for n in seen_names},
                        {n: sentry_nc[n][eval_ds] for n in seen_names},
                        alpha=alpha,
                        top_k=2,
                    )
                    sentry_hard_fused = fuse_expert_probabilities(
                        sentry_routing,
                        exp_logits,
                        exp_cids,
                        n_global,
                        fallback_logits=fallback_u,
                        mode="defer_to_clip",
                        deferral_mode="hard",
                    )
                    sentry_top2_fused = fuse_expert_probabilities(
                        sentry_top2_routing,
                        exp_logits,
                        exp_cids,
                        n_global,
                        fallback_logits=fallback_u,
                        mode="defer_to_clip",
                        deferral_mode="boundary_smooth",
                    )
                    sentry_smooth_fused = fuse_expert_probabilities(
                        sentry_routing,
                        exp_logits,
                        exp_cids,
                        n_global,
                        fallback_logits=fallback_u,
                        mode="defer_to_clip",
                        deferral_mode="boundary_smooth",
                    )
                    sentry_v25_routing = _route_from_precomputed(
                        seen_names,
                        {n: sentry_p[n][eval_ds] for n in seen_names},
                        {n: sentry_nc[n][eval_ds] for n in seen_names},
                        alpha=alpha,
                        top_k=top_k,
                        rank_by_expert=(
                            {n: ncm_max_cos[n][eval_ds] for n in seen_names}
                            if tie_breaker == "ncm_cosine"
                            else None
                        ),
                    )
                    sentry_v25_fused = fuse_expert_probabilities(
                        sentry_v25_routing,
                        exp_logits,
                        exp_cids,
                        n_global,
                        fallback_logits=fallback_u,
                        mode="defer_to_clip",
                        deferral_mode="vocab_aware_smooth",
                        vocab_semantic_scale=vocab_semantic_scale,
                    )
                    rank_v25 = (
                        sentry_v25_routing.ranking_scores
                        if sentry_v25_routing.ranking_scores is not None
                        else -sentry_v25_routing.nonconformity
                    )
                    top1_v25_idx = torch.where(
                        sentry_v25_routing.accepted,
                        sentry_v25_routing.selected_expert.clamp_min(0),
                        rank_v25.argmax(dim=1),
                    )
                    v25_sel = torch.where(
                        sentry_v25_fused.deferred_to_clip,
                        torch.full_like(top1_v25_idx, -1),
                        top1_v25_idx,
                    )
                    sh_ok = (sentry_hard_fused.predicted_class == gt).numpy().astype(np.float64)
                    st2_ok = (sentry_top2_fused.predicted_class == gt).numpy().astype(np.float64)
                    ss_ok = (sentry_smooth_fused.predicted_class == gt).numpy().astype(np.float64)
                    sv25_ok = (sentry_v25_fused.predicted_class == gt).numpy().astype(np.float64)
                    order_mats["SENTRY-VL Hard"][step, eval_idx] = 100.0 * float(sh_ok.mean())
                    order_mats["SENTRY-VL Top-2"][step, eval_idx] = 100.0 * float(st2_ok.mean())
                    order_mats["SENTRY-VL v2.4 (Ours)"][step, eval_idx] = 100.0 * float(ss_ok.mean())
                    order_mats["SENTRY-VL v2.5 (Ours)"][step, eval_idx] = 100.0 * float(sv25_ok.mean())

                    # 10. MMRL++ Oracle (Task-ID Upper Bound)
                    if is_seen_task:
                        orc_local = specialist_logits[seed][eval_ds][eval_ds].float().argmax(dim=-1)
                        orc_pred = vocab.local_to_global[eval_ds][orc_local]
                    else:
                        orc_pred = zs_pred
                    orc_ok = (orc_pred == gt).numpy().astype(np.float64)
                    order_mats["MMRL++ Oracle"][step, eval_idx] = 100.0 * float(orc_ok.mean())

                    # Hijack tracking on unseen future tasks (eval_idx > step)
                    if not is_seen_task:
                        hijack_counts["MMRL++ + NCM"][0] += n_eval
                        hijack_counts["MMRL++ + NCM"][1] += n_eval
                        hijack_counts["MMRL++ + Raw Energy"][0] += n_eval
                        hijack_counts["MMRL++ + Raw Energy"][1] += n_eval
                        hijack_counts["Diagonal Conformal (v1)"][0] += int(diag_routing.accepted.sum().item())
                        hijack_counts["Diagonal Conformal (v1)"][1] += n_eval
                        hijack_counts["SENTRY-VL v2.4 (Ours)"][0] += int(sentry_routing.accepted.sum().item())
                        hijack_counts["SENTRY-VL v2.4 (Ours)"][1] += n_eval
                        hijack_counts["SENTRY-VL v2.5 (Ours)"][0] += int((~sentry_v25_fused.deferred_to_clip).sum().item())
                        hijack_counts["SENTRY-VL v2.5 (Ours)"][1] += n_eval

                        np_routing = np_router.route(test_feats_norm[eval_ds])
                        hijack_counts["SENTRY-VL NP (Ablation)"][0] += int(np_routing.accepted.sum().item())
                        hijack_counts["SENTRY-VL NP (Ablation)"][1] += n_eval

                    # Collect primary-order bootstrap correctness & error decomposition
                    if is_primary:
                        ok_map = {
                            "Zero-Shot CLIP": zs_ok,
                            "RAIL-Primal": rp_ok,
                            "RAIL-Dual": rd_ok,
                            "MMRL++ Naive Fusion": naive_ok,
                            "MMRL++ + NCM": ncm_ok,
                            "MMRL++ + Raw Energy": eng_ok,
                            "Diagonal Conformal (v1)": diag_ok,
                            "SENTRY-VL Hard": sh_ok,
                            "SENTRY-VL Top-2": st2_ok,
                            "SENTRY-VL v2.4 (Ours)": ss_ok,
                            "SENTRY-VL v2.5 (Ours)": sv25_ok,
                            "MMRL++ Oracle": orc_ok,
                        }
                        if step == t_count - 1:
                            for m_name, ok_arr in ok_map.items():
                                boot_last_correct[m_name][eval_ds].append(ok_arr)
                                final_per_ds[m_name][eval_ds].append(100.0 * float(ok_arr.mean()))
                        if not is_seen_task:
                            for m_name, ok_arr in ok_map.items():
                                boot_transfer_correct[m_name][eval_ds].append(ok_arr)

                        if step < t_count - 1:
                            gt_np = gt.numpy()
                            dom_np = np.full(n_eval, eval_idx, dtype=np.int64)
                            seen_np = np.full(n_eval, is_seen_task, dtype=bool)
                            ed_pairs = [
                                ("MMRL++ Naive Fusion", naive_pred.numpy(), naive_sel.numpy()),
                                ("MMRL++ + NCM", ncm_pred.numpy(), ncm_sel.numpy()),
                                ("MMRL++ + Raw Energy", eng_pred.numpy(), eng_sel.numpy()),
                                ("Diagonal Conformal (v1)", diag_fused.predicted_class.numpy(), diag_routing.selected_expert.numpy()),
                                ("SENTRY-VL Hard", sentry_hard_fused.predicted_class.numpy(), sentry_routing.selected_expert.numpy()),
                                ("SENTRY-VL v2.4 (Ours)", sentry_smooth_fused.predicted_class.numpy(), sentry_routing.selected_expert.numpy()),
                                ("SENTRY-VL v2.5 (Ours)", sentry_v25_fused.predicted_class.numpy(), v25_sel.numpy()),
                            ]
                            for m_name, p_np, s_np in ed_pairs:
                                ed_buf[m_name]["y"].append(gt_np)
                                ed_buf[m_name]["p"].append(p_np)
                                ed_buf[m_name]["dom"].append(dom_np)
                                ed_buf[m_name]["sel"].append(s_np)
                                ed_buf[m_name]["seen"].append(seen_np)
                                if step == mid_step:
                                    ed_mid_buf[m_name]["y"].append(gt_np)
                                    ed_mid_buf[m_name]["p"].append(p_np)
                                    ed_mid_buf[m_name]["dom"].append(dom_np)
                                    ed_mid_buf[m_name]["sel"].append(s_np)
                                    ed_mid_buf[m_name]["seen"].append(seen_np)

                if step < t_count - 1:
                    for m_name, (hij, tot) in hijack_counts.items():
                        if tot > 0:
                            hijack_records.append(
                                {
                                    "order": order_name,
                                    "seed": int(seed),
                                    "method": m_name,
                                    "num_experts": step + 1,
                                    "hijack_rate_pct": 100.0 * float(hij) / float(tot),
                                }
                            )

            for m_name in method_names:
                acc_mats[order_name][m_name].append(order_mats[m_name])

            if is_primary:
                for m_name in err_decomp_methods:
                    b = ed_buf[m_name]
                    if b["y"]:
                        err_decomp_records[m_name].append(
                            decompose_routing_errors(
                                true_global_labels=np.concatenate(b["y"]),
                                pred_global_labels=np.concatenate(b["p"]),
                                true_domain_ids=np.concatenate(b["dom"]),
                                selected_expert_ids=np.concatenate(b["sel"]),
                                seen_domain_mask=np.concatenate(b["seen"]),
                            )
                        )
                    bm = ed_mid_buf[m_name]
                    if bm["y"]:
                        err_decomp_mid_records[m_name].append(
                            decompose_routing_errors(
                                true_global_labels=np.concatenate(bm["y"]),
                                pred_global_labels=np.concatenate(bm["p"]),
                                true_domain_ids=np.concatenate(bm["dom"]),
                                selected_expert_ids=np.concatenate(bm["sel"]),
                                seen_domain_mask=np.concatenate(bm["seen"]),
                            )
                        )

            if verbose:
                s_met = compute_xtail_metrics(order_mats["SENTRY-VL v2.4 (Ours)"])
                s25_met = compute_xtail_metrics(order_mats["SENTRY-VL v2.5 (Ours)"])
                o_met = compute_xtail_metrics(order_mats["MMRL++ Oracle"])
                r_met = compute_xtail_metrics(order_mats["RAIL-Primal"])
                print(
                    f"  [{order_name} | seed={seed}] "
                    f"v2.5 Avg={s25_met['average']:.2f} Tr={s25_met['transfer']:.2f} Last={s25_met['last']:.2f} | "
                    f"v2.4 Avg={s_met['average']:.2f} Last={s_met['last']:.2f} | "
                    f"RAIL-P Avg={r_met['average']:.2f} Last={r_met['last']:.2f} | "
                    f"Oracle Avg={o_met['average']:.2f} Last={o_met['last']:.2f}"
                )

            del rail_primal, rail_dual
            if str(rail_device) != "cpu" and torch.cuda.is_available():
                torch.cuda.empty_cache()

    # -----------------------------------------------------------------------
    # Aggregate all DataFrames & JSON payloads matching src/plotting.py
    # -----------------------------------------------------------------------

    # 1. Order stability table (Fig 04)
    order_rows: List[Dict[str, Any]] = []
    for order_name in orders:
        for m_name in method_names:
            per_seed_m = [compute_xtail_metrics(mat) for mat in acc_mats[order_name][m_name]]
            order_rows.append(
                {
                    "order": order_name,
                    "method": m_name,
                    "transfer": float(np.mean([d["transfer"] for d in per_seed_m])),
                    "transfer_std": float(np.std([d["transfer"] for d in per_seed_m], ddof=0)),
                    "average": float(np.mean([d["average"] for d in per_seed_m])),
                    "average_std": float(np.std([d["average"] for d in per_seed_m], ddof=0)),
                    "last": float(np.mean([d["last"] for d in per_seed_m])),
                    "last_std": float(np.std([d["last"] for d in per_seed_m], ddof=0)),
                    "hm_transfer_last": float(np.mean([d["hm_transfer_last"] for d in per_seed_m])),
                }
            )
    order_stability_df = pd.DataFrame(order_rows)

    # 2. Table 1 master summary (averaged across ALL 4 orders & all seeds, plus cross-order std)
    oracle_last_global = float(
        order_stability_df[order_stability_df["method"] == "MMRL++ Oracle"]["last"].mean()
    )
    table1_rows: List[Dict[str, Any]] = []
    for m_name in method_names:
        sub_ord = order_stability_df[order_stability_df["method"] == m_name]
        all_seed_order_metrics = [
            compute_xtail_metrics(mat)
            for order_name in orders
            for mat in acc_mats[order_name][m_name]
        ]
        # Primary order seed stats + all-order macro stats
        prim_metrics = [compute_xtail_metrics(mat) for mat in acc_mats[primary_order_name][m_name]]
        t_mean = float(np.mean([d["transfer"] for d in all_seed_order_metrics]))
        a_mean = float(np.mean([d["average"] for d in all_seed_order_metrics]))
        l_mean = float(np.mean([d["last"] for d in all_seed_order_metrics]))
        table1_rows.append(
            {
                "method": m_name,
                "transfer_mean": round(t_mean, 2),
                "transfer_std": round(float(np.std([d["transfer"] for d in all_seed_order_metrics], ddof=0)), 2),
                "average_mean": round(a_mean, 2),
                "average_std": round(float(np.std([d["average"] for d in all_seed_order_metrics], ddof=0)), 2),
                "last_mean": round(l_mean, 2),
                "last_std": round(float(np.std([d["last"] for d in all_seed_order_metrics], ddof=0)), 2),
                "hm_transfer_last": round(harmonic_mean(t_mean, l_mean), 2),
                "order1_average_mean": round(float(np.mean([d["average"] for d in prim_metrics])), 2),
                "order1_last_mean": round(float(np.mean([d["last"] for d in prim_metrics])), 2),
                "cross_order_std_average": round(float(sub_ord["average"].std(ddof=0)), 2),
                "oracle_retention_last_pct": round(100.0 * l_mean / max(1e-6, oracle_last_global), 2),
            }
        )
    table1_df = pd.DataFrame(table1_rows)

    # 3. Step trajectory on primary order (Fig 02)
    step_traj_methods = [
        "Zero-Shot CLIP",
        "RAIL-Primal",
        "MMRL++ Naive Fusion",
        "MMRL++ + NCM",
        "Diagonal Conformal (v1)",
        "SENTRY-VL v2.4 (Ours)",
        "SENTRY-VL v2.5 (Ours)",
        "MMRL++ Oracle",
    ]
    step_rows: List[Dict[str, Any]] = []
    for m_name in step_traj_methods:
        step_rows.extend(_build_step_trajectory_rows(acc_mats[primary_order_name][m_name], m_name))
    step_trajectory_df = pd.DataFrame(step_rows)

    # 4. Per-dataset final-step grouped bars (Fig 03)
    per_ds_methods = [
        "Zero-Shot CLIP",
        "RAIL-Primal",
        "MMRL++ Naive Fusion",
        "Diagonal Conformal (v1)",
        "SENTRY-VL v2.4 (Ours)",
        "SENTRY-VL v2.5 (Ours)",
        "MMRL++ Oracle",
    ]
    per_ds_rows: List[Dict[str, Any]] = []
    for ds in canonical_datasets:
        for m_name in per_ds_methods:
            vals = final_per_ds[m_name][ds]
            per_ds_rows.append(
                {
                    "dataset": ds,
                    "method": m_name,
                    "mean": float(np.mean(vals)),
                    "std": float(np.std(vals, ddof=0)),
                }
            )
    per_dataset_df = pd.DataFrame(per_ds_rows)

    # 5. Error decomposition (Fig 05) — pooled over t=1..T-1 + t=5 snapshot
    def _agg_err(records_by_method: Mapping[str, List[Dict[str, float]]]) -> pd.DataFrame:
        rows = []
        for m_name in err_decomp_methods:
            recs = records_by_method[m_name]
            if not recs:
                continue
            row: Dict[str, Any] = {"method": m_name}
            for k in recs[0].keys():
                row[k] = round(float(np.mean([r[k] for r in recs])), 3)
            rows.append(row)
        return pd.DataFrame(rows)

    error_decomposition_df = _agg_err(err_decomp_records)
    error_decomposition_t5_df = _agg_err(err_decomp_mid_records)

    # 6. Hijack-vs-tasks curve (Fig 06) — aggregated across orders & seeds
    hijack_raw_df = pd.DataFrame(hijack_records)
    if not hijack_raw_df.empty:
        hijack_df = (
            hijack_raw_df.groupby(["method", "num_experts"], as_index=False)
            .agg(
                hijack_rate_pct=("hijack_rate_pct", "mean"),
                std=("hijack_rate_pct", lambda s: float(np.std(s, ddof=0))),
            )
        )
    else:
        hijack_df = pd.DataFrame(columns=["method", "num_experts", "hijack_rate_pct", "std"])

    # 7. Routing confusion matrix JSON (Fig 08)
    row_sums = cm_counts.sum(axis=1, keepdims=True)
    cm_pct = np.where(row_sums > 0, 100.0 * cm_counts / np.maximum(row_sums, 1.0), 0.0)
    routing_cm_payload = {
        "matrix_pct": np.round(cm_pct, 2).tolist(),
        "row_labels": list(canonical_datasets),
        "col_labels": list(canonical_datasets) + ["CLIP Deferral"],
    }

    # 8. Stratified paired bootstrap 95% CIs (SENTRY-VL v2.5 Ours vs every baseline including v2.4)
    boot_rows: List[Dict[str, Any]] = []
    ref_method = "SENTRY-VL v2.5 (Ours)"
    for split_label, store in [("Last", boot_last_correct), ("Transfer", boot_transfer_correct)]:
        ref_groups = {
            ds: np.concatenate(arrs)
            for ds, arrs in store[ref_method].items()
            if len(arrs) > 0
        }
        if not ref_groups:
            continue
        for other in method_names:
            if other == ref_method:
                continue
            other_groups = {ds: np.concatenate(store[other][ds]) for ds in ref_groups}
            ci = stratified_paired_bootstrap_ci(
                ref_groups,
                other_groups,
                num_resamples=bootstrap_resamples,
                seed=42,
            )
            boot_rows.append(
                {
                    "metric": split_label,
                    "method_a": ref_method,
                    "method_b": other,
                    "mean_diff_pct": round(ci.mean_diff, 3),
                    "ci_low_pct": round(ci.ci_low, 3),
                    "ci_high_pct": round(ci.ci_high, 3),
                    "p_value_two_sided": round(ci.p_value_two_sided, 5),
                }
            )
    bootstrap_df = pd.DataFrame(boot_rows)

    # Persist everything if output_dir is specified
    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        table1_df.to_csv(output_dir / "table1_xtail10_summary.csv", index=False)
        bootstrap_df.to_csv(output_dir / "table1_bootstrap_cis.csv", index=False)
        step_trajectory_df.to_csv(output_dir / "xtail_step_trajectory.csv", index=False)
        per_dataset_df.to_csv(output_dir / "xtail_per_dataset.csv", index=False)
        order_stability_df.to_csv(output_dir / "xtail_order_stability.csv", index=False)
        error_decomposition_df.to_csv(output_dir / "error_decomposition.csv", index=False)
        error_decomposition_t5_df.to_csv(output_dir / "error_decomposition_t5.csv", index=False)
        hijack_df.to_csv(output_dir / "hijack_vs_tasks.csv", index=False)
        hijack_raw_df.to_csv(output_dir / "hijack_vs_tasks_raw.csv", index=False)
        (output_dir / "routing_confusion_matrix.json").write_text(
            json.dumps(routing_cm_payload, indent=2), encoding="utf-8"
        )
        (output_dir / "memory_and_params.json").write_text(
            json.dumps(memory_summary, indent=2), encoding="utf-8"
        )

    return {
        "table1": table1_df,
        "bootstrap_cis": bootstrap_df,
        "step_trajectory": step_trajectory_df,
        "per_dataset": per_dataset_df,
        "order_stability": order_stability_df,
        "error_decomposition": error_decomposition_df,
        "error_decomposition_t5": error_decomposition_t5_df,
        "hijack_vs_tasks": hijack_df,
        "routing_confusion_matrix": routing_cm_payload,
        "memory_and_params": memory_summary,
    }
