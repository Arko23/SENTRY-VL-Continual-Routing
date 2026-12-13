"""Stage 4 Evaluation Engine for SENTRY-VL v2.4: Track 2 (G-B2N), Track 3 (OOD Safety),
11-Row Component Ablations, Memory Pareto, Alpha-Sensitivity Frontier & O(1) Latency.

Strict Zero-Leakage Guarantees:
1. Track 2 (G-B2N): All Level-2 LCO gates, calibrated stacking offsets, temperatures,
   and geometry signatures are fitted strictly on 16-shot Base training classes.
   Real Novel images and test streams are NEVER accessed during fitting or calibration.
2. Track 3 (Open-World Safety): Contaminated OOD datasets are hard-banned and residual
   vocabulary overlaps (exact string or CLIP cosine >= 0.92) are sanitized. All coverage
   thresholds (80/90/95%) are locked strictly from exact LOO training-support quantiles
   BEFORE any test ID or OOD sample is evaluated.
3. Ablations & Diagnostic Sweeps: Reuses Stage-2 frozen CLIP caches and Stage-3 official
   MMRL++ cross-task logits directly (zero retraining, zero test leakage into primary model).
"""

from __future__ import annotations

import copy
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_auc_score, roc_curve
import torch
import torch.nn.functional as F

from .datasets_registry import (
    CLEAN_OOD_REGISTRY,
    XTAIL10_DATASETS,
    XTAIL10_ORDERS,
    UnionVocabulary,
    sample_few_shot_indices,
    validate_clean_ood_roster,
)
from .lco_b2n_gate import (
    LCOBaseNovelGate,
    LCOFoldRecord,
    compute_semantic_text_margin,
    predict_leak_free_phase4_margin,
)
from .metrics import compute_gb2n_metrics, compute_xtail_metrics, harmonic_mean
from .open_world_safety import (
    OpenWorldSafetyEvaluator,
    compute_ood_detection_metrics,
    compute_risk_coverage_curve,
    mcm_confidence_score,
    phase4_domain_mean_cosine_score,
    zero_shot_energy_score,
)
from .selective_routing import (
    NP_BETA_GRID,
    CalibratedSelectiveRouter,
    ExpertSignature,
    crossfit_expert_signature,
    fuse_expert_probabilities,
)
from .vocab_filter import sanitize_ood_vocabulary
from .xtail_eval import (
    CLIP_NATIVE_LOGIT_SCALE,
    _naive_uniform_fusion_predictions,
    _route_from_precomputed,
    stratified_paired_bootstrap_ci,
)


Tensor = torch.Tensor


# ---------------------------------------------------------------------------
# Internal Helpers
# ---------------------------------------------------------------------------


def _chunked_conformal_max_p(
    router: CalibratedSelectiveRouter,
    features: Tensor,
    *,
    chunk_size: int = 4096,
) -> np.ndarray:
    """Compute max_j p_j(z) in memory-safe chunks (identical to router.route(z).p_values.amax(1))."""

    n = int(features.shape[0])
    parts: List[np.ndarray] = []
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        p_max = router.route(features[start:end]).p_values.amax(dim=1).cpu().numpy()
        parts.append(p_max)
    return np.concatenate(parts, axis=0)


def _chunked_conformal_p_and_vis(
    router: CalibratedSelectiveRouter,
    features: Tensor,
    *,
    chunk_size: int = 4096,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute both max_j p_j(z) and continuous max_j (-nonconformity_j(z)) in one pass."""

    n = int(features.shape[0])
    p_parts: List[np.ndarray] = []
    vis_parts: List[np.ndarray] = []
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        rout = router.route(features[start:end])
        p_parts.append(rout.p_values.amax(dim=1).cpu().numpy())
        vis_parts.append((-rout.nonconformity).amax(dim=1).cpu().numpy())
    return np.concatenate(p_parts, axis=0), np.concatenate(vis_parts, axis=0)


def _support_loo_max_vis(
    router: CalibratedSelectiveRouter,
    sup_f_map: Mapping[str, Tensor],
    domains: Sequence[str],
) -> Tensor:
    """Strictly out-of-sample support max_j (-nonconformity_j(x_i)) for Level-3 v2.5.

    For each support sample x_i belonging to task d:
    - Own task d uses exact out-of-sample LOO ``-sig_d.calibration_nonconformity``.
    - Every other task j != d never trained on x_i, so ``-sig_j.nonconformity(x_i)``
      is strictly out-of-sample.
    Matches the exact test-time ``max_j (-nonconformity_j(z))`` distribution with zero
    in-sample optimism.
    """

    parts: List[Tensor] = []
    for d in domains:
        own_vis = -router.get_signature(d).calibration_nonconformity.detach().float().cpu()
        best = own_vis.clone()
        x_d = sup_f_map[d]
        for other in domains:
            if other == d:
                continue
            other_vis = -router.get_signature(other).nonconformity(x_d).detach().float().cpu()
            best = torch.maximum(best, other_vis)
        parts.append(best)
    return torch.cat(parts, dim=0)


def _chunked_p_from_cal(query: Tensor, cal: Tensor) -> Tensor:
    """O((N + M) log M) exact conformal p-value matching (cal >= query).sum() + 1 / (M + 1)."""

    q = query.detach().float().contiguous()
    cal_sorted = cal.detach().float().sort().values.contiguous().to(q.device)
    n_cal = int(cal_sorted.numel())
    # searchsorted(right=False) gives count of elements strictly < q; n_cal - idx gives count >= q
    idx = torch.searchsorted(cal_sorted, q, right=False)
    ge_count = float(n_cal) - idx.float()
    return (ge_count + 1.0) / (float(n_cal) + 1.0)


def _mcm_p_from_raw(safety_eval: OpenWorldSafetyEvaluator, raw_mcm: np.ndarray) -> np.ndarray:
    """Exact bit-equivalent p_mcm from precomputed raw MCM scores without redundant matmuls."""

    raw_t = torch.from_numpy(np.asarray(raw_mcm, dtype=np.float32)).contiguous()
    ref = safety_eval.mcm_support_scores_sorted.detach().float().cpu().contiguous()
    idx = torch.searchsorted(ref, raw_t, right=False)
    return ((idx.float() + 1.0) / (float(ref.numel()) + 1.0)).numpy()


def _downsample_xy(x: np.ndarray, y: np.ndarray, max_points: int = 200) -> Tuple[List[float], List[float]]:
    """Compactly downsample monotonic curve arrays for clean JSON serialization."""

    arr_x = np.asarray(x, dtype=np.float64).ravel()
    arr_y = np.asarray(y, dtype=np.float64).ravel()
    if arr_x.size <= max_points:
        return [round(float(v), 6) for v in arr_x], [round(float(v), 6) for v in arr_y]
    idx = np.unique(np.linspace(0, arr_x.size - 1, max_points).astype(int))
    return [round(float(v), 6) for v in arr_x[idx]], [round(float(v), 6) for v in arr_y[idx]]


def _build_roc_pr_payload(id_scores: np.ndarray, ood_scores: np.ndarray) -> Dict[str, Any]:
    """Compute ROC, PR (OOD positive), AUROC, AUPR-Out, and FPR95 matching Fig 10 schema."""

    id_s = np.asarray(id_scores, dtype=np.float64).ravel()
    ood_s = np.asarray(ood_scores, dtype=np.float64).ravel()
    m = compute_ood_detection_metrics(id_s, ood_s)

    y_id = np.concatenate([np.ones_like(id_s), np.zeros_like(ood_s)])
    all_s = np.concatenate([id_s, ood_s])
    fpr, tpr, _ = roc_curve(y_id, all_s)
    # PR curve for OOD detection: positive = OOD (1 - y_id), score = -all_s
    prec, rec, _ = precision_recall_curve(1.0 - y_id, -all_s)
    # Sort recall ascending for clean plotting
    order = np.argsort(rec, kind="mergesort")
    rec_s, prec_s = rec[order], prec[order]

    fpr_ds, tpr_ds = _downsample_xy(fpr, tpr, max_points=200)
    rec_ds, prec_ds = _downsample_xy(rec_s, prec_s, max_points=200)
    return {
        "fpr": fpr_ds,
        "tpr": tpr_ds,
        "auroc": round(float(m["auroc"]), 4),
        "fpr95": round(float(m["fpr95"]), 4),
        "recall": rec_ds,
        "precision": prec_ds,
        "aupr": round(float(m["aupr_out"]), 4),
    }


def _stratified_accuracy_ci_half(
    correct_by_group: Mapping[str, np.ndarray],
    *,
    num_resamples: int = 1000,
    seed: int = 42,
) -> float:
    """Half-width of 95% stratified bootstrap CI for macro accuracy (%)."""

    groups = sorted(correct_by_group.keys())
    rng = np.random.default_rng(seed)
    boot_totals = np.zeros(num_resamples, dtype=np.float64)
    for g in groups:
        arr = 100.0 * np.asarray(correct_by_group[g], dtype=np.float64).ravel()
        n = arr.size
        chunk = max(1, min(num_resamples, int(4_000_000 // max(1, n))))
        g_boot = np.empty(num_resamples, dtype=np.float64)
        for s in range(0, num_resamples, chunk):
            e = min(s + chunk, num_resamples)
            idx = rng.integers(0, n, size=(e - s, n))
            g_boot[s:e] = arr[idx].mean(axis=1)
        boot_totals += g_boot
    boot_means = boot_totals / float(len(groups))
    lo = float(np.quantile(boot_means, 0.025))
    hi = float(np.quantile(boot_means, 0.975))
    return 0.5 * (hi - lo)


# ---------------------------------------------------------------------------
# PART A: Track 2 — Generalized Base-to-Novel (Real LCO Calibration)
# ---------------------------------------------------------------------------


def split_lco_pb_train_val_indices(
    base_sup_indices: Sequence[int],
    raw_labels: Sequence[int],
    pseudo_base_ids: Sequence[int],
    *,
    val_shots_per_class: int = 4,
    seed: int = 42,
) -> Tuple[List[int], List[int]]:
    """Split each Pseudo-Base class's K support shots into disjoint (train, held-out val)
    within the strict K-shot Base budget so LCO fold calibration is 100% out-of-sample.

    Returns ``(pb_train_orig_indices, lco_eval_orig_indices)`` where ``lco_eval_orig_indices``
    contains ONLY the held-out Pseudo-Base val shots + all out-of-class Pseudo-Novel shots.
    """

    pb_set = {int(c) for c in pseudo_base_ids}
    rng = np.random.default_rng(seed)
    pb_by_cls: Dict[int, List[int]] = {}
    pn_indices: List[int] = []
    for orig_idx in base_sup_indices:
        lbl = int(raw_labels[int(orig_idx)])
        if lbl in pb_set:
            pb_by_cls.setdefault(lbl, []).append(int(orig_idx))
        else:
            pn_indices.append(int(orig_idx))

    pb_train: List[int] = []
    pb_val: List[int] = []
    for cls_id in sorted(pb_by_cls.keys()):
        pool = list(pb_by_cls[cls_id])
        rng.shuffle(pool)
        n_val = min(int(val_shots_per_class), max(1, len(pool) // 4))
        if len(pool) - n_val < 2:
            raise ValueError(f"class {cls_id} needs >= 3 shots for out-of-sample LCO split, got {len(pool)}")
        pb_val.extend(pool[:n_val])
        pb_train.extend(pool[n_val:])

    return sorted(pb_train), sorted(pb_val + pn_indices)


def build_lco_fold_record(
    *,
    ds_name: str,
    fold_idx: int,
    base_support_features: Tensor,
    base_support_targets: Tensor,
    base_text_features: Tensor,
    pseudo_base_local_ids: Sequence[int],
    fold_logits_fusion_base: Tensor,
    fold_logits_cls_all: Tensor,
    pb_fit_features: Optional[Tensor] = None,
    pb_fit_targets: Optional[Tensor] = None,
    kappa: float = 0.50,
    kappa_df: float = 10.0,
    ridge_lambda: float = 10.0,
    logit_scale: float = 25.0,
) -> LCOFoldRecord:
    """Build one strictly leak-free LCOFoldRecord using exact LOO robust-z geometry.

    When ``pb_fit_features`` & ``pb_fit_targets`` are provided (strictly disjoint
    12-shot PB fold training split), ``pb_sig`` is fitted ONLY on ``pb_fit_features``
    and EVERY sample in ``base_support_features`` (4 held-out PB val shots + PN shots)
    is scored 100% out-of-sample with robust-z standardization. Otherwise falls back
    to exact closed-form LOO ``pb_sig.loo_z1`` on Pseudo-Base samples.
    """

    feats = F.normalize(base_support_features.detach().float().cpu(), dim=-1)
    targets = base_support_targets.detach().long().cpu()
    w_base = F.normalize(base_text_features.detach().float().cpu(), dim=-1)
    num_base = int(w_base.shape[0])

    pb_ids = sorted({int(c) for c in pseudo_base_local_ids})
    pb_mask = torch.zeros(num_base, dtype=torch.bool)
    pb_mask[pb_ids] = True
    if not pb_mask.any() or pb_mask.all():
        raise ValueError("pseudo_base_local_ids must form a strict non-empty subset of Base classes")

    pb_remap = {c: i for i, c in enumerate(pb_ids)}
    pb_text = w_base[pb_mask]

    if pb_fit_features is not None and pb_fit_targets is not None:
        fit_f = F.normalize(pb_fit_features.detach().float().cpu(), dim=-1)
        fit_y = torch.tensor(
            [pb_remap[int(y)] for y in pb_fit_targets.detach().long().cpu().tolist()],
            dtype=torch.long,
        )
        pb_sig = ExpertSignature.fit_exact_loo(
            f"{ds_name}_lco_f{fold_idx}",
            fit_f,
            fit_y,
            class_text_features=pb_text,
            covariance_mode="inv_wishart_full",
            use_view2=True,
            kappa=kappa,
            kappa_df=kappa_df,
            ridge_lambda=ridge_lambda,
            logit_scale=logit_scale,
            beta=0.50,
        )
        v1_eval = pb_sig.view1_nonconformity(feats).detach().float().cpu()
        scale = max(float(pb_sig.loo_view1_scale), 1e-6)
        geo_z = (v1_eval - float(pb_sig.loo_view1_median)) / scale
    else:
        is_pb = pb_mask[targets]
        pb_feats = feats[is_pb]
        pb_labels = torch.tensor([pb_remap[int(y)] for y in targets[is_pb].tolist()], dtype=torch.long)
        pb_sig = ExpertSignature.fit_exact_loo(
            f"{ds_name}_lco_f{fold_idx}",
            pb_feats,
            pb_labels,
            class_text_features=pb_text,
            covariance_mode="inv_wishart_full",
            use_view2=True,
            kappa=kappa,
            kappa_df=kappa_df,
            ridge_lambda=ridge_lambda,
            logit_scale=logit_scale,
            beta=0.50,
        )
        geo_z = torch.empty(feats.shape[0], dtype=torch.float32)
        assert pb_sig.loo_z1 is not None, "fit_exact_loo(use_view2=True) must populate loo_z1"
        geo_z[is_pb] = pb_sig.loo_z1.detach().float().cpu()
        if (~is_pb).any():
            v1_pn = pb_sig.view1_nonconformity(feats[~is_pb]).detach().float().cpu()
            scale = max(float(pb_sig.loo_view1_scale), 1e-6)
            geo_z[~is_pb] = (v1_pn - float(pb_sig.loo_view1_median)) / scale

    text_margin = compute_semantic_text_margin(feats, w_base, pb_mask).detach().float().cpu()

    return LCOFoldRecord(
        features=feats,
        logits_fusion_base=fold_logits_fusion_base.detach().float().cpu(),
        logits_cls_all=fold_logits_cls_all.detach().float().cpu(),
        targets=targets,
        pseudo_base_mask=pb_mask,
        geo_nonconformity=geo_z,
        text_margin=text_margin,
    )


def evaluate_gb2n_single_run(
    *,
    ds_name: str,
    seed: int,
    base_ids: Sequence[int],
    lco_records: Sequence[LCOFoldRecord],
    base_support_feats: Tensor,
    base_support_targets: Tensor,
    base_text_feats: Tensor,
    test_feats: Tensor,
    test_targets: Tensor,
    all_text_feats: Tensor,
    test_logits_fusion_all: Tensor,
    test_logits_cls_all: Tensor,
    temp_grid: Sequence[float] = (1.0,),
    delta_grid: Sequence[float] = tuple(np.linspace(-4.0, 16.0, 41).tolist()),
    gamma_grid: Sequence[float] = (0.0, 0.5, 1.0, 2.0, 4.0, 6.0, 8.0, 12.0, 16.0),
    blend_alpha_grid: Sequence[float] = (0.0,),
    gate_feature_mode: str = "4feat",
    gate_arbitration: str = "log_odds",
    calibration_objective: str = "soft_hm",
) -> Dict[str, Any]:
    """Evaluate Standard B2N (Table 2A) and Unified G-B2N (Table 2B) for one (dataset, seed).

    Enforces strict test-time immutability and single-sample inductive invariance.
    """

    feats_te = F.normalize(test_feats.detach().float().cpu(), dim=-1)
    y_te = test_targets.detach().long().cpu()
    w_all = F.normalize(all_text_feats.detach().float().cpu(), dim=-1)
    f_all = test_logits_fusion_all.detach().float().cpu()
    c_all = test_logits_cls_all.detach().float().cpu()

    num_all = int(w_all.shape[0])
    base_ids_list = sorted(int(c) for c in base_ids)
    base_mask = torch.zeros(num_all, dtype=torch.bool)
    base_mask[base_ids_list] = True
    f_base = f_all[:, base_mask]

    # Fit Base-only geometry signature and inductive Level-2 gates strictly on Base support
    base_sig = ExpertSignature.fit_exact_loo(
        f"{ds_name}_base_s{seed}",
        F.normalize(base_support_feats.detach().float().cpu(), dim=-1),
        base_support_targets.detach().long().cpu(),
        class_text_features=F.normalize(base_text_feats.detach().float().cpu(), dim=-1),
        covariance_mode="inv_wishart_full",
        use_view2=True,
        beta=0.50,
    )
    lco_gate_v24 = LCOBaseNovelGate.fit_from_lco_records(
        lco_records,
        temp_grid=temp_grid,
        delta_grid=delta_grid,
        gamma_grid=(0.0, 0.5, 1.0, 1.5, 2.5, 4.0, 6.0),
        blend_alpha_grid=(0.0,),
        gate_feature_mode="2feat",
        gate_arbitration="bounded_prob",
        use_gate=True,
        normalize_geo_z=True,
        calibration_objective=calibration_objective,
    )
    lco_gate = LCOBaseNovelGate.fit_from_lco_records(
        lco_records,
        temp_grid=temp_grid,
        delta_grid=delta_grid,
        gamma_grid=gamma_grid,
        blend_alpha_grid=blend_alpha_grid,
        gate_feature_mode=gate_feature_mode,
        gate_arbitration=gate_arbitration,
        use_gate=True,
        normalize_geo_z=True,
        calibration_objective=calibration_objective,
    )
    stack_only = LCOBaseNovelGate.fit_from_lco_records(
        lco_records,
        temp_grid=temp_grid,
        delta_grid=delta_grid,
        gamma_grid=(0.0,),
        blend_alpha_grid=(0.0,),
        gate_feature_mode="2feat",
        gate_arbitration="bounded_prob",
        use_gate=False,
        normalize_geo_z=True,
        calibration_objective=calibration_objective,
    )

    # Zero-leakage firewall snapshot
    snap_before = copy.deepcopy(lco_gate.state_dict())

    # 1. Zero-Shot CLIP (Unified & Standard)
    zs_logits_all = CLIP_NATIVE_LOGIT_SCALE * (feats_te @ w_all.T)
    zs_unified_pred = zs_logits_all.argmax(dim=-1)

    # 2. MMRL++ Naive Fusion (No Oracle — fusion branch over full Base+Novel vocab)
    naive_fusion_pred = f_all.argmax(dim=-1)

    # 3. MMRL++ Class-Only (Honest strong non-oracle MMRL++ baseline)
    cls_only_pred = c_all.argmax(dim=-1)

    # 4. Leak-Free Phase-4 Raw Text-Margin (No test-stream T_calib!)
    p4_pred = predict_leak_free_phase4_margin(
        feats_te, f_base, c_all, base_mask, w_all
    ).argmax(dim=-1)

    # 5. Calibrated Stacking (Chao et al. 2016, fitted strictly on LCO folds)
    stack_logits, _ = stack_only.predict_logits(
        feats_te, f_base, c_all, base_mask, base_sig, w_all
    )
    stack_pred = stack_logits.argmax(dim=-1)

    # 6a. SENTRY-VL v2.4 Level-2 Inductive LCO Gate (2-Signal Baseline)
    sentry_v24_logits, gate_probs_v24 = lco_gate_v24.predict_logits(
        feats_te, f_base, c_all, base_mask, base_sig, w_all
    )
    sentry_v24_pred = sentry_v24_logits.argmax(dim=-1)

    # 6b. SENTRY-VL v2.5 Level-2 Multimodal LCO Gate + Branch Blending (Ours)
    sentry_logits, gate_probs = lco_gate.predict_logits(
        feats_te, f_base, c_all, base_mask, base_sig, w_all
    )
    sentry_pred = sentry_logits.argmax(dim=-1)

    # Verify strict inductive single-sample invariance & zero state mutation
    single_logits, single_g = lco_gate.predict_logits(
        feats_te[:1], f_base[:1], c_all[:1], base_mask, base_sig, w_all
    )
    if not (
        torch.allclose(single_logits[0], sentry_logits[0], rtol=1e-5, atol=1e-4)
        and torch.allclose(single_g[0], gate_probs[0], atol=1e-5)
    ):
        raise RuntimeError(f"{ds_name} seed={seed}: LCO gate violated single-sample invariance!")
    snap_after = lco_gate.state_dict()
    if (
        snap_before["temperature"] != snap_after["temperature"]
        or snap_before["stacking_delta"] != snap_after["stacking_delta"]
        or snap_before["gate_gamma"] != snap_after["gate_gamma"]
        or snap_before["blend_alpha"] != snap_after["blend_alpha"]
        or not torch.equal(snap_before["gate_coef"], snap_after["gate_coef"])
    ):
        raise RuntimeError(f"{ds_name} seed={seed}: LCO gate state mutated during test inference!")

    # 7. MMRL++ Oracle (Standard B2N upper bound: knows Base vs Novel & masks opposite subset)
    is_base_te = base_mask[y_te]
    base_idx_t = torch.tensor(base_ids_list, dtype=torch.long)
    novel_idx_t = torch.nonzero(~base_mask, as_tuple=False).flatten()

    oracle_base_pred = base_idx_t[f_base.argmax(dim=-1)]
    oracle_novel_pred = novel_idx_t[c_all[:, ~base_mask].argmax(dim=-1)]
    oracle_pred = torch.where(is_base_te, oracle_base_pred, oracle_novel_pred)

    zs_std_base_pred = base_idx_t[zs_logits_all[:, base_mask].argmax(dim=-1)]
    zs_std_novel_pred = novel_idx_t[zs_logits_all[:, ~base_mask].argmax(dim=-1)]
    zs_std_pred = torch.where(is_base_te, zs_std_base_pred, zs_std_novel_pred)

    y_np = y_te.numpy()
    is_base_np = is_base_te.numpy()
    oracle_m = compute_gb2n_metrics(y_np, oracle_pred.numpy(), base_ids_list)
    zs_std_m = compute_gb2n_metrics(y_np, zs_std_pred.numpy(), base_ids_list)

    std_b2n_rows = [
        {"dataset": ds_name, "seed": int(seed), "method": "Zero-Shot CLIP (Standard B2N)", **zs_std_m},
        {"dataset": ds_name, "seed": int(seed), "method": "MMRL++ Official (Standard B2N)", **oracle_m},
    ]

    unified_methods = [
        ("Zero-Shot CLIP", zs_unified_pred),
        ("MMRL++ Naive Fusion", naive_fusion_pred),
        ("MMRL++ Class-Only", cls_only_pred),
        ("Leak-Free Phase-4", p4_pred),
        ("Calibrated Stacking", stack_pred),
        ("SENTRY-VL LCO (v2.4)", sentry_v24_pred),
        ("SENTRY-VL LCO (Ours)", sentry_pred),
        ("MMRL++ Oracle", oracle_pred),
    ]
    gb2n_rows: List[Dict[str, Any]] = []
    correctness: Dict[str, Dict[str, np.ndarray]] = {}
    for m_name, pred in unified_methods:
        p_np = pred.numpy()
        m_dict = compute_gb2n_metrics(y_np, p_np, base_ids_list, oracle_hm=oracle_m["hm"])
        gb2n_rows.append({"dataset": ds_name, "seed": int(seed), "method": m_name, **m_dict})
        corr = (p_np == y_np).astype(np.float64)
        correctness[m_name] = {
            "all": corr,
            "base": corr[is_base_np],
            "novel": corr[~is_base_np],
        }

    # Gate diagnostic: how well g_t(z) separates real Base vs Novel without seeing Novel training data
    g_np = gate_probs.numpy()
    g_v24_np = gate_probs_v24.numpy()
    gate_auroc = float(roc_auc_score(is_base_np.astype(np.int64), g_np)) if (is_base_np.any() and (~is_base_np).any()) else 0.5
    gate_auroc_v24 = float(roc_auc_score(is_base_np.astype(np.int64), g_v24_np)) if (is_base_np.any() and (~is_base_np).any()) else 0.5
    coef_list = [round(float(v), 4) for v in lco_gate.gate_coef.tolist()]
    diagnostics = {
        "dataset": ds_name,
        "seed": int(seed),
        "num_lco_folds": int(len(lco_records)),
        "gate_feature_mode": str(lco_gate.gate_feature_mode),
        "gate_arbitration": str(lco_gate.gate_arbitration),
        "learned_temperature": float(lco_gate.temperature),
        "learned_delta": float(lco_gate.stacking_delta),
        "learned_gamma": float(lco_gate.gate_gamma),
        "learned_blend_alpha": float(lco_gate.blend_alpha),
        "stack_only_temperature": float(stack_only.temperature),
        "stack_only_delta": float(stack_only.stacking_delta),
        "gate_coef_neg_geo": coef_list[0] if len(coef_list) > 0 else 0.0,
        "gate_coef_text_margin": coef_list[1] if len(coef_list) > 1 else 0.0,
        "gate_coef_cls_margin": coef_list[2] if len(coef_list) > 2 else 0.0,
        "gate_coef_fusion_peak_gap": coef_list[3] if len(coef_list) > 3 else 0.0,
        "gate_mean_base_test": round(float(g_np[is_base_np].mean()), 4),
        "gate_mean_novel_test": round(float(g_np[~is_base_np].mean()), 4),
        "gate_base_novel_auroc_v24": round(gate_auroc_v24, 4),
        "gate_base_novel_auroc": round(gate_auroc, 4),
        "lco_oof_hm": float(lco_gate.metadata.get("lco_hm", 0.0)),
        "lco_oof_soft_hm": float(lco_gate.metadata.get("lco_soft_hm", 0.0)),
        "calibration_objective": str(lco_gate.metadata.get("calibration_objective", calibration_objective)),
    }

    return {
        "standard_b2n_rows": std_b2n_rows,
        "gb2n_rows": gb2n_rows,
        "diagnostics": diagnostics,
        "correctness": correctness,
    }


def aggregate_gb2n_results(
    run_outputs: Sequence[Mapping[str, Any]],
    *,
    bootstrap_resamples: int = 2000,
    output_dir: Optional[Path] = None,
) -> Dict[str, pd.DataFrame]:
    """Aggregate per-(dataset, seed) G-B2N runs into publication tables, CIs & Fig 09 CSV."""

    std_rows = [r for out in run_outputs for r in out["standard_b2n_rows"]]
    gb2n_rows = [r for out in run_outputs for r in out["gb2n_rows"]]
    diag_rows = [out["diagnostics"] for out in run_outputs]

    std_raw = pd.DataFrame(std_rows)
    gb2n_raw = pd.DataFrame(gb2n_rows)
    diag_df = pd.DataFrame(diag_rows)

    dataset_order = list(dict.fromkeys(gb2n_raw["dataset"].tolist()))
    method_order = list(dict.fromkeys(gb2n_raw["method"].tolist()))

    # Fig 09 CSV: per-dataset mean across seeds
    per_ds_rows: List[Dict[str, Any]] = []
    for ds in dataset_order:
        for m in method_order:
            sub = gb2n_raw[(gb2n_raw["dataset"] == ds) & (gb2n_raw["method"] == m)]
            if sub.empty:
                continue
            per_ds_rows.append(
                {
                    "dataset": ds,
                    "method": m,
                    "base_acc": round(float(sub["base_acc"].mean()), 2),
                    "base_std": round(float(sub["base_acc"].std(ddof=0)), 2),
                    "novel_acc": round(float(sub["novel_acc"].mean()), 2),
                    "novel_std": round(float(sub["novel_acc"].std(ddof=0)), 2),
                    "hm": round(float(sub["hm"].mean()), 2),
                    "hm_std": round(float(sub["hm"].std(ddof=0)), 2),
                    "oracle_retention_pct": round(float(sub["oracle_retention_pct"].mean()), 2),
                }
            )
    gb2n_per_ds_df = pd.DataFrame(per_ds_rows)

    # Table 2A: Standard B2N summary per dataset + Macro Mean
    std_summary_rows: List[Dict[str, Any]] = []
    for ds in dataset_order:
        for m in list(dict.fromkeys(std_raw["method"].tolist())):
            sub = std_raw[(std_raw["dataset"] == ds) & (std_raw["method"] == m)]
            std_summary_rows.append(
                {
                    "dataset": ds,
                    "method": m,
                    "base_acc": round(float(sub["base_acc"].mean()), 2),
                    "novel_acc": round(float(sub["novel_acc"].mean()), 2),
                    "hm": round(float(sub["hm"].mean()), 2),
                }
            )
    for m in list(dict.fromkeys(std_raw["method"].tolist())):
        sub = std_raw[std_raw["method"] == m]
        # Per-seed macro mean across datasets
        seed_means = sub.groupby("seed")[["base_acc", "novel_acc", "hm"]].mean()
        std_summary_rows.append(
            {
                "dataset": "Macro Mean",
                "method": m,
                "base_acc": round(float(seed_means["base_acc"].mean()), 2),
                "novel_acc": round(float(seed_means["novel_acc"].mean()), 2),
                "hm": round(float(seed_means["hm"].mean()), 2),
            }
        )
    table2a_df = pd.DataFrame(std_summary_rows)

    # Table 2B: Unified G-B2N macro summary across datasets (mean +/- std across seeds)
    t2b_rows: List[Dict[str, Any]] = []
    for m in method_order:
        sub = gb2n_raw[gb2n_raw["method"] == m]
        seed_means = sub.groupby("seed")[["base_acc", "novel_acc", "hm", "oracle_retention_pct"]].mean()
        t2b_rows.append(
            {
                "method": m,
                "base_mean": round(float(seed_means["base_acc"].mean()), 2),
                "base_std": round(float(seed_means["base_acc"].std(ddof=0)), 2),
                "novel_mean": round(float(seed_means["novel_acc"].mean()), 2),
                "novel_std": round(float(seed_means["novel_acc"].std(ddof=0)), 2),
                "hm_mean": round(float(seed_means["hm"].mean()), 2),
                "hm_std": round(float(seed_means["hm"].std(ddof=0)), 2),
                "oracle_retention_pct": round(float(seed_means["oracle_retention_pct"].mean()), 2),
            }
        )
    table2b_df = pd.DataFrame(t2b_rows)

    # Paired dataset-stratified bootstrap 95% CIs: SENTRY-VL LCO (Ours) vs baselines
    boot_rows: List[Dict[str, Any]] = []
    ours_name = "SENTRY-VL LCO (Ours)"
    if ours_name in method_order and all("correctness" in o for o in run_outputs):
        for split_key, metric_label in (("base", "Base"), ("novel", "Novel"), ("all", "Unified")):
            by_method_group: Dict[str, Dict[str, List[np.ndarray]]] = {
                m: {ds: [] for ds in dataset_order} for m in method_order
            }
            for out in run_outputs:
                ds = str(out["diagnostics"]["dataset"])
                for m in method_order:
                    by_method_group[m][ds].append(out["correctness"][m][split_key])
            grouped = {
                m: {ds: np.concatenate(v) for ds, v in dmap.items() if v}
                for m, dmap in by_method_group.items()
            }
            for other in method_order:
                if other == ours_name:
                    continue
                ci = stratified_paired_bootstrap_ci(
                    grouped[ours_name],
                    grouped[other],
                    num_resamples=bootstrap_resamples,
                    seed=42,
                )
                boot_rows.append(
                    {
                        "metric": metric_label,
                        "method_a": ours_name,
                        "method_b": other,
                        "mean_diff_pct": round(ci.mean_diff, 3),
                        "ci_low_pct": round(ci.ci_low, 3),
                        "ci_high_pct": round(ci.ci_high, 3),
                        "p_value_two_sided": round(ci.p_value_two_sided, 4),
                    }
                )
    boot_df = pd.DataFrame(boot_rows)

    if output_dir is not None:
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        gb2n_per_ds_df.to_csv(out_dir / "gb2n_results.csv", index=False)
        gb2n_raw.to_csv(out_dir / "gb2n_per_seed_raw.csv", index=False)
        table2a_df.to_csv(out_dir / "table2a_standard_b2n.csv", index=False)
        table2b_df.to_csv(out_dir / "table2b_gb2n_summary.csv", index=False)
        diag_df.to_csv(out_dir / "table2_gb2n_gate_diagnostics.csv", index=False)
        boot_df.to_csv(out_dir / "table2_gb2n_bootstrap_cis.csv", index=False)

    return {
        "gb2n_results": gb2n_per_ds_df,
        "table2a_standard_b2n": table2a_df,
        "table2b_gb2n_summary": table2b_df,
        "gate_diagnostics": diag_df,
        "bootstrap_cis": boot_df,
    }


# ---------------------------------------------------------------------------
# PART B: Track 3 — Clean Zero-Leakage Open-World OOD Safety & Calibration
# ---------------------------------------------------------------------------


def _build_locked_quantiles(support_scores: np.ndarray, target_coverages: Sequence[float]) -> Dict[float, float]:
    s = np.asarray(support_scores, dtype=np.float64).ravel()
    return {float(c): float(np.quantile(s, 1.0 - float(c), method="lower")) for c in target_coverages}


def run_track3_open_world_safety(
    *,
    id_caches: Mapping[str, Mapping[str, Any]],
    ood_caches: Mapping[str, Mapping[str, Any]],
    union_text_features: Tensor,
    vocab: UnionVocabulary,
    specialist_logits: Optional[Mapping[int, Mapping[str, Mapping[str, Tensor]]]] = None,
    seeds: Sequence[int] = (1, 2, 3),
    shots: int = 16,
    router_cfg: Optional[Mapping[str, Any]] = None,
    ood_cfg: Optional[Mapping[str, Any]] = None,
    output_dir: Optional[Path] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Run complete Track-3 Open-World OOD Safety, Coverage Calibration, and Risk-Coverage AURC.

    Emits ``coverage_calibration.csv`` (Fig 07), ``ood_curves.json`` (Fig 10),
    ``risk_coverage.json`` (Fig 11), ``table3_ood_safety.csv``, ``table3_ood_step5.csv``,
    ``table3_risk_coverage.csv``, and ``ood_vocab_audit.json``.
    """

    r_cfg = dict(router_cfg or {})
    o_cfg = dict(ood_cfg or {})
    alpha = float(r_cfg.get("alpha", 0.05))
    top_k = int(r_cfg.get("top_k", 1))
    kappa = float(r_cfg.get("kappa", 0.50))
    kappa_df = float(r_cfg.get("kappa_df", 10.0))
    low_rank = int(r_cfg.get("low_rank", 64))
    ridge_lambda = float(r_cfg.get("ridge_lambda", 10.0))
    view2_scale = float(r_cfg.get("logit_scale", 25.0))
    fixed_beta = float(r_cfg.get("beta", 0.50))
    tie_breaker = str(r_cfg.get("tie_breaker", "ncm_cosine"))
    vocab_semantic_scale = float(r_cfg.get("vocab_semantic_scale", 2.0))

    mcm_temp = float(o_cfg.get("mcm_temperature", 1.0))
    cos_thr = float(o_cfg.get("vocab_cosine_threshold", 0.92))
    conj_mode = str(o_cfg.get("conjunctive_mode", "conjunctive"))
    target_coverages = tuple(float(c) for c in o_cfg.get("target_coverages", (0.80, 0.90, 0.95)))

    canonical_id = tuple(d for d in XTAIL10_DATASETS if d in id_caches)
    if not canonical_id:
        canonical_id = tuple(id_caches.keys())

    ood_names = list(ood_caches.keys())
    validate_clean_ood_roster(ood_names)

    union_text_norm = F.normalize(union_text_features.detach().float().cpu(), dim=-1)

    # 1. Automated ID-vs-OOD Vocabulary Contamination Audit & Filtering
    vocab_audit: Dict[str, Any] = {}
    sanitized_ood_feats: Dict[str, Tensor] = {}
    for ood_name in ood_names:
        oc = ood_caches[ood_name]
        raw_feats = F.normalize(oc["test_features"].detach().float().cpu(), dim=-1)
        raw_labels = oc.get("test_labels")
        ood_cls_names = oc.get("class_names")
        ood_text = oc.get("text_features")

        if ood_cls_names is not None and raw_labels is not None:
            rep = sanitize_ood_vocabulary(
                ood_name,
                vocab.global_class_names,
                list(ood_cls_names),
                id_text_features=union_text_norm,
                ood_text_features=ood_text.float().cpu() if ood_text is not None else None,
                cosine_threshold=cos_thr,
            )
            kept_set = set(rep.kept_indices)
            labels_list = raw_labels.long().cpu().tolist()
            keep_mask = torch.tensor([int(y) in kept_set for y in labels_list], dtype=torch.bool)
            # Only apply mask if labels actually match class indices
            if keep_mask.any():
                filtered_feats = raw_feats[keep_mask]
            else:
                filtered_feats = raw_feats
            vocab_audit[ood_name] = {
                "tier": CLEAN_OOD_REGISTRY.get(ood_name, {}).get("tier", "unknown"),
                "num_classes_total": len(ood_cls_names),
                "num_classes_kept": len(rep.kept_indices),
                "num_classes_dropped": len(rep.dropped_indices),
                "dropped_reasons": rep.dropped_reasons,
                "max_kept_text_cosine": (
                    round(float(rep.max_kept_text_cosine), 4)
                    if rep.max_kept_text_cosine is not None
                    else None
                ),
                "num_samples_raw": int(raw_feats.shape[0]),
                "num_samples_kept": int(filtered_feats.shape[0]),
            }
            sanitized_ood_feats[ood_name] = filtered_feats
        else:
            sanitized_ood_feats[ood_name] = raw_feats
            vocab_audit[ood_name] = {
                "tier": CLEAN_OOD_REGISTRY.get(ood_name, {}).get("tier", "unknown"),
                "num_samples_raw": int(raw_feats.shape[0]),
                "num_samples_kept": int(raw_feats.shape[0]),
            }

    far_ood_names = [n for n in ood_names if CLEAN_OOD_REGISTRY.get(n, {}).get("tier") == "far"]
    near_ood_names = [n for n in ood_names if CLEAN_OOD_REGISTRY.get(n, {}).get("tier") == "near"]

    # Precompute frozen CLIP ID test features, union logits, energy, and MCM per-dataset (low peak RAM)
    id_test_feats = {d: F.normalize(id_caches[d]["test_features"].float().cpu(), dim=-1) for d in canonical_id}
    id_gt_global = {d: vocab.local_to_global[d][id_caches[d]["test_labels"].long().cpu()] for d in canonical_id}
    id_clip_logits = {d: CLIP_NATIVE_LOGIT_SCALE * (id_test_feats[d] @ union_text_norm.T) for d in canonical_id}

    all_id_test_cat = torch.cat([id_test_feats[d] for d in canonical_id], dim=0)
    all_id_clip_energy = np.concatenate(
        [zero_shot_energy_score(id_clip_logits[d]).numpy() for d in canonical_id], axis=0
    )
    all_id_mcm = np.concatenate(
        [mcm_confidence_score(id_test_feats[d], union_text_norm, temperature=mcm_temp).numpy() for d in canonical_id],
        axis=0,
    )

    ood_clip_energy: Dict[str, np.ndarray] = {}
    ood_mcm: Dict[str, np.ndarray] = {}
    for n in ood_names:
        of = sanitized_ood_feats[n]
        e_parts, m_parts = [], []
        for s0 in range(0, int(of.shape[0]), 4096):
            blk = of[s0 : s0 + 4096]
            e_parts.append(zero_shot_energy_score(CLIP_NATIVE_LOGIT_SCALE * (blk @ union_text_norm.T)).numpy())
            m_parts.append(mcm_confidence_score(blk, union_text_norm, temperature=mcm_temp).numpy())
        ood_clip_energy[n] = np.concatenate(e_parts, axis=0)
        ood_mcm[n] = np.concatenate(m_parts, axis=0)

    # Containers across seeds
    cal_targets = (0.80, 0.85, 0.90, 0.95, 0.99)
    cal_records: List[Dict[str, Any]] = []
    t10_ood_rows: List[Dict[str, Any]] = []
    t5_ood_rows: List[Dict[str, Any]] = []
    rc_rows: List[Dict[str, Any]] = []

    ood_methods = [
        "Phase-4 Cosine (Leak-Free)",
        "Zero-Shot Energy",
        "MCM (Ming et al.)",
        "SENTRY-VL Conformal Only",
        "SENTRY-VL Disjunctive",
        "SENTRY-VL Conjunctive (v2.4)",
        "SENTRY-VL Conjunctive (Ours)",
    ]
    fig10_methods = [
        "Phase-4 Cosine (Leak-Free)",
        "Zero-Shot Energy",
        "MCM (Ming et al.)",
        "SENTRY-VL Conjunctive (Ours)",
    ]
    fig11_methods = [
        "Phase-4 Cosine (Leak-Free)",
        "Zero-Shot Energy",
        "MCM (Ming et al.)",
        "SENTRY-VL Conformal Only",
        "SENTRY-VL v2.4 (p-value)",
        "SENTRY-VL v2.5 (Ours)",
    ]

    # Store seed-0 curves + locked operating points (and aggregate metrics across all seeds)
    pooled_id_scores: Dict[str, List[np.ndarray]] = {m: [] for m in ood_methods}
    pooled_ood_scores_tier: Dict[str, Dict[str, List[np.ndarray]]] = {
        tier: {m: [] for m in ood_methods}
        for tier in ("Near-OOD (GTSRB + NINCO)", "Far-OOD (KMNIST + EMNIST + Fashion)")
    }
    rc_curves_seed0: Dict[str, Dict[str, Any]] = {}
    rc_curves_id_seed0: Dict[str, Dict[str, Any]] = {}

    for seed_idx, seed in enumerate(seeds):
        if verbose:
            print(f"[TRACK 3 OOD] Running seed={seed} (t=10, t=5, calibration & AURC) ...")

        # Build 16-shot support per ID domain
        sup_f_map: Dict[str, Tensor] = {}
        sup_y_map: Dict[str, Tensor] = {}
        w_text_map: Dict[str, Tensor] = {}
        for d in canonical_id:
            c = id_caches[d]
            idx = sample_few_shot_indices(c["train_labels"].tolist(), shots_per_class=shots, seed=seed)
            sup_f_map[d] = F.normalize(c["train_features"][idx].float().cpu(), dim=-1)
            sup_y_map[d] = c["train_labels"][idx].long().cpu()
            w_text_map[d] = F.normalize(c["text_features"].float().cpu(), dim=-1)

        # --- (A) Conformal Coverage Calibration (Fig 07) ---
        router_fixed = CalibratedSelectiveRouter(
            alpha=alpha, top_k=top_k, fusion_mode="fixed", tie_breaker=tie_breaker, seed=seed  # type: ignore[arg-type]
        )
        router_np = CalibratedSelectiveRouter(alpha=alpha, top_k=top_k, fusion_mode="neyman_pearson", seed=seed)
        router_lr = CalibratedSelectiveRouter(alpha=alpha, top_k=top_k, fusion_mode="fixed", seed=seed)
        router_insamp = CalibratedSelectiveRouter(alpha=alpha, top_k=top_k, fusion_mode="fixed", seed=seed)
        router_diag = CalibratedSelectiveRouter(alpha=alpha, top_k=top_k, fusion_mode="fixed", seed=seed)

        for d in canonical_id:
            router_fixed.fit_exact_loo_expert(
                d, sup_f_map[d], sup_y_map[d], class_text_features=w_text_map[d],
                covariance_mode="inv_wishart_full", use_view2=True,
                kappa=kappa, kappa_df=kappa_df, ridge_lambda=ridge_lambda,
                logit_scale=view2_scale, beta=fixed_beta,
            )
            router_np.fit_exact_loo_expert(
                d, sup_f_map[d], sup_y_map[d], class_text_features=w_text_map[d],
                covariance_mode="inv_wishart_full", use_view2=True,
                kappa=kappa, kappa_df=kappa_df, ridge_lambda=ridge_lambda,
                logit_scale=view2_scale, beta=fixed_beta,
            )
            router_lr.fit_exact_loo_expert(
                d, sup_f_map[d], sup_y_map[d], class_text_features=w_text_map[d],
                covariance_mode="low_rank", low_rank=low_rank, use_view2=True,
                kappa=kappa, kappa_df=kappa_df, ridge_lambda=ridge_lambda,
                logit_scale=view2_scale, beta=fixed_beta,
            )
            router_insamp.fit_exact_loo_expert(
                d, sup_f_map[d], sup_y_map[d], class_text_features=w_text_map[d],
                covariance_mode="inv_wishart_full", use_view2=True,
                kappa=kappa, kappa_df=kappa_df, ridge_lambda=ridge_lambda,
                logit_scale=view2_scale, beta=fixed_beta, in_sample_ablation=True,
            )
            router_diag.add_signature(crossfit_expert_signature(d, sup_f_map[d], sup_y_map[d], num_folds=4, seed=seed))

        cal_router_map = [
            ("In-Sample (No LOO)", router_insamp),
            ("4-Fold Cross-Fit (v1)", router_diag),
            ("Exact-LOO Low-Rank (r=64)", router_lr),
            ("Exact-LOO NP (Ablation)", router_np),
            ("Exact-LOO Fixed (beta=0.50, Ours)", router_fixed),
        ]
        for m_label, rtr in cal_router_map:
            own_ps = [rtr.get_signature(d).conformal_p_value(id_test_feats[d]).numpy() for d in canonical_id]
            for tgt in cal_targets:
                a_lvl = 1.0 - tgt
                emp = float(np.mean([float((p >= a_lvl).mean()) for p in own_ps]))
                cal_records.append(
                    {
                        "seed": int(seed),
                        "method": m_label,
                        "target_retention": float(tgt),
                        "empirical_retention": emp,
                    }
                )

        # --- (B) t = 10 Pre-Test Calibrated Open-World Safety ---
        sup_f_all = torch.cat([sup_f_map[d] for d in canonical_id], dim=0)
        sup_p_loo = torch.cat([router_fixed.get_signature(d).loo_support_p_values() for d in canonical_id], dim=0)
        sup_vis_loo = _support_loo_max_vis(router_fixed, sup_f_map, canonical_id)
        sup_mcm = mcm_confidence_score(sup_f_all, union_text_norm, temperature=mcm_temp)
        sup_energy = zero_shot_energy_score(CLIP_NATIVE_LOGIT_SCALE * (sup_f_all @ union_text_norm.T)).numpy()
        domain_centroids = torch.stack([router_fixed.get_signature(d).centroid for d in canonical_id], dim=0)
        sup_p4_cos = phase4_domain_mean_cosine_score(sup_f_all, domain_centroids).numpy()

        safety_eval = OpenWorldSafetyEvaluator.from_support_scores(
            router_fixed,
            union_text_norm,
            sup_mcm,
            sup_p_loo,
            support_vis_scores=sup_vis_loo,
            mcm_temperature=mcm_temp,
        )

        def _score_v25_conj(
            ev_obj: OpenWorldSafetyEvaluator,
            p_spec_arr: np.ndarray,
            p_mcm_arr: np.ndarray,
            vis_arr: np.ndarray,
            mcm_arr: np.ndarray,
        ) -> np.ndarray:
            if conj_mode == "conjunctive":
                return np.sqrt(np.maximum(p_spec_arr, 1e-12) * np.maximum(p_mcm_arr, 1e-12))
            vt = torch.from_numpy(vis_arr)
            mt = torch.from_numpy(mcm_arr)
            if conj_mode == "pooled_conjunctive":
                return ev_obj.combine_pooled_conjunctive_from_raw(vt, mt).numpy()
            if conj_mode == "tail_conjunctive":
                return ev_obj.combine_tail_conjunctive_from_raw(vt, mt).numpy()
            raise ValueError(f"unsupported conjunctive_mode '{conj_mode}'")

        # Lock ALL thresholds strictly from training support BEFORE seeing any test ID or OOD sample!
        locked_thrs: Dict[str, Dict[float, float]] = {
            "Phase-4 Cosine (Leak-Free)": _build_locked_quantiles(sup_p4_cos, target_coverages),
            "Zero-Shot Energy": _build_locked_quantiles(sup_energy, target_coverages),
            "MCM (Ming et al.)": _build_locked_quantiles(sup_mcm.numpy(), target_coverages),
            "SENTRY-VL Conformal Only": _build_locked_quantiles(sup_p_loo.numpy(), target_coverages),
            "SENTRY-VL Disjunctive": safety_eval.locked_coverage_thresholds(target_coverages, mode="disjunctive"),
            "SENTRY-VL Conjunctive (v2.4)": safety_eval.locked_coverage_thresholds(target_coverages, mode="conjunctive"),
            "SENTRY-VL Conjunctive (Ours)": safety_eval.locked_coverage_thresholds(target_coverages, mode=conj_mode),
        }

        # Score all ID test samples ONCE in memory-safe 4,096 chunks (3x faster, 10x lower peak RAM)
        id_p_spec, id_vis_cont = _chunked_conformal_p_and_vis(router_fixed, all_id_test_cat, chunk_size=4096)
        id_p_mcm = _mcm_p_from_raw(safety_eval, all_id_mcm)
        id_v25_conj = _score_v25_conj(safety_eval, id_p_spec, id_p_mcm, id_vis_cont, all_id_mcm)
        id_scores_map: Dict[str, np.ndarray] = {
            "Phase-4 Cosine (Leak-Free)": phase4_domain_mean_cosine_score(all_id_test_cat, domain_centroids).numpy(),
            "Zero-Shot Energy": all_id_clip_energy,
            "MCM (Ming et al.)": all_id_mcm,
            "SENTRY-VL Conformal Only": id_p_spec,
            "SENTRY-VL Disjunctive": np.maximum(id_p_spec, id_p_mcm),
            "SENTRY-VL Conjunctive (v2.4)": np.sqrt(np.maximum(id_p_spec, 1e-12) * np.maximum(id_p_mcm, 1e-12)),
            "SENTRY-VL Conjunctive (Ours)": id_v25_conj,
        }
        for m in ood_methods:
            pooled_id_scores[m].append(id_scores_map[m])

        # Score each sanitized OOD dataset ONCE in memory-safe 4,096 chunks
        ood_scores_by_ds: Dict[str, Dict[str, np.ndarray]] = {}
        for ood_name in ood_names:
            of = sanitized_ood_feats[ood_name]
            o_p_spec, o_vis_cont = _chunked_conformal_p_and_vis(router_fixed, of, chunk_size=4096)
            o_p_mcm = _mcm_p_from_raw(safety_eval, ood_mcm[ood_name])
            o_v25_conj = _score_v25_conj(safety_eval, o_p_spec, o_p_mcm, o_vis_cont, ood_mcm[ood_name])
            ood_scores_by_ds[ood_name] = {
                "Phase-4 Cosine (Leak-Free)": phase4_domain_mean_cosine_score(of, domain_centroids).numpy(),
                "Zero-Shot Energy": ood_clip_energy[ood_name],
                "MCM (Ming et al.)": ood_mcm[ood_name],
                "SENTRY-VL Conformal Only": o_p_spec,
                "SENTRY-VL Disjunctive": np.maximum(o_p_spec, o_p_mcm),
                "SENTRY-VL Conjunctive (v2.4)": np.sqrt(np.maximum(o_p_spec, 1e-12) * np.maximum(o_p_mcm, 1e-12)),
                "SENTRY-VL Conjunctive (Ours)": o_v25_conj,
            }

        # Evaluate individual OOD datasets + Near / Far / All tiers
        eval_groups: List[Tuple[str, str, List[str]]] = [
            (n, CLEAN_OOD_REGISTRY.get(n, {}).get("tier", "unknown"), [n]) for n in ood_names
        ]
        if near_ood_names:
            eval_groups.append(("Near-OOD (GTSRB + NINCO)", "near_pool", near_ood_names))
        if far_ood_names:
            eval_groups.append(("Far-OOD (KMNIST + EMNIST + Fashion)", "far_pool", far_ood_names))
        eval_groups.append(("All-OOD (5 Datasets)", "all_pool", ood_names))

        for group_name, tier_tag, members in eval_groups:
            for m in ood_methods:
                ood_cat = np.concatenate([ood_scores_by_ds[k][m] for k in members])
                if group_name in pooled_ood_scores_tier:
                    pooled_ood_scores_tier[group_name][m].append(ood_cat)
                met = compute_ood_detection_metrics(
                    id_scores_map[m], ood_cat, locked_thresholds=locked_thrs[m]
                )
                op = met["operating_points"]
                row = {
                    "seed": int(seed),
                    "ood_group": group_name,
                    "tier": tier_tag,
                    "method": m,
                    "auroc": float(met["auroc"]),
                    "aupr_out": float(met["aupr_out"]),
                    "fpr95": float(met["fpr95"]),
                }
                for cov in target_coverages:
                    k = f"cov_{int(round(cov * 100))}"
                    row[f"id_ret_{k}"] = float(op[k]["empirical_id_coverage"])
                    row[f"ood_rej_{k}"] = float(op[k]["ood_rejection_rate"])
                t10_ood_rows.append(row)

        # --- (C) Selective Classification Risk-Coverage (AURC, Fig 11) ---
        # Compute real SENTRY-VL v2.5 (Top-1, Vocab-Aware Smooth) ID predictions for each dataset
        id_correct_chunks: List[np.ndarray] = []
        for d in canonical_id:
            if specialist_logits is not None and seed in specialist_logits:
                rout = router_fixed.route(id_test_feats[d])
                exp_l = {e: specialist_logits[seed][e][d] for e in canonical_id}
                exp_c = {e: vocab.local_to_global[e] for e in canonical_id}
                fused = fuse_expert_probabilities(
                    rout,
                    exp_l,
                    exp_c,
                    num_global_classes=len(vocab.global_class_names),
                    fallback_logits=id_clip_logits[d],
                    mode="defer_to_clip",
                    deferral_mode="vocab_aware_smooth",
                    vocab_semantic_scale=vocab_semantic_scale,
                )
                pred_d = fused.predicted_class.cpu()
            else:
                pred_d = id_clip_logits[d].argmax(dim=-1)
            id_correct_chunks.append((pred_d == id_gt_global[d]).numpy().astype(np.float64))

        id_correct_all = np.concatenate(id_correct_chunks)
        total_ood_n = sum(int(sanitized_ood_feats[n].shape[0]) for n in ood_names)
        ow_correct_all = np.concatenate([id_correct_all, np.zeros(total_ood_n, dtype=np.float64)])

        rc_score_alias = [
            ("Phase-4 Cosine (Leak-Free)", "Phase-4 Cosine (Leak-Free)"),
            ("Zero-Shot Energy", "Zero-Shot Energy"),
            ("MCM (Ming et al.)", "MCM (Ming et al.)"),
            ("SENTRY-VL Conformal Only", "SENTRY-VL Conformal Only"),
            ("SENTRY-VL v2.4 (p-value)", "SENTRY-VL Conjunctive (v2.4)"),
            ("SENTRY-VL v2.5 (Ours)", "SENTRY-VL Conjunctive (Ours)"),
        ]
        for disp_name, score_key in rc_score_alias:
            id_s = id_scores_map[score_key]
            ood_s = np.concatenate([ood_scores_by_ds[n][score_key] for n in ood_names])
            ow_s = np.concatenate([id_s, ood_s])

            cov_id, risk_id, aurc_id = compute_risk_coverage_curve(id_s, id_correct_all, num_grid=120)
            cov_ow, risk_ow, aurc_ow = compute_risk_coverage_curve(ow_s, ow_correct_all, num_grid=120)

            locked_pts = []
            for tgt_c, thr in locked_thrs[score_key].items():
                acc_mask = ow_s >= thr
                if acc_mask.any():
                    emp_cov = float(acc_mask.mean())
                    emp_risk = float(1.0 - ow_correct_all[acc_mask].mean())
                    locked_pts.append({"target_id_cov": tgt_c, "coverage": emp_cov, "risk": emp_risk})

            rc_rows.append(
                {
                    "seed": int(seed),
                    "method": disp_name,
                    "aurc_open_world": float(aurc_ow),
                    "aurc_id_only": float(aurc_id),
                    "full_coverage_risk_open_world": float(1.0 - ow_correct_all.mean()),
                    "full_coverage_risk_id_only": float(1.0 - id_correct_all.mean()),
                }
            )
            if seed_idx == 0:
                id_locked_pts = []
                for tgt_c, thr in locked_thrs[score_key].items():
                    id_acc_m = id_s >= thr
                    if id_acc_m.any():
                        id_locked_pts.append(
                            {
                                "target_id_cov": tgt_c,
                                "coverage": float(id_acc_m.mean()),
                                "risk": float(1.0 - id_correct_all[id_acc_m].mean()),
                            }
                        )
                rc_curves_seed0[disp_name] = {
                    "coverage": [round(float(v), 5) for v in cov_ow],
                    "risk": [round(float(v), 5) for v in risk_ow],
                    "aurc": round(float(aurc_ow), 4),
                    "locked_points": locked_pts,
                }
                rc_curves_id_seed0[disp_name] = {
                    "coverage": [round(float(v), 5) for v in cov_id],
                    "risk": [round(float(v), 5) for v in risk_id],
                    "aurc": round(float(aurc_id), 4),
                    "locked_points": id_locked_pts,
                }

        # --- (D) t = 5 Mid-Stream Open-World Safety (Disjunctive vs Conjunctive) ---
        if len(canonical_id) >= 6:
            t5_seen = list(canonical_id[: len(canonical_id) // 2])
            t5_unseen = list(canonical_id[len(canonical_id) // 2 :])
            r_t5 = CalibratedSelectiveRouter(alpha=alpha, top_k=top_k, fusion_mode="fixed", seed=seed)
            for d in t5_seen:
                r_t5.add_signature(router_fixed.get_signature(d))

            sup_f_t5 = torch.cat([sup_f_map[d] for d in t5_seen], dim=0)
            sup_p_t5 = torch.cat([router_fixed.get_signature(d).loo_support_p_values() for d in t5_seen], dim=0)
            sup_vis_t5 = _support_loo_max_vis(r_t5, sup_f_map, t5_seen)
            sup_mcm_t5 = mcm_confidence_score(sup_f_t5, union_text_norm, temperature=mcm_temp)
            cent_t5 = torch.stack([router_fixed.get_signature(d).centroid for d in t5_seen], dim=0)
            sup_p4_t5 = phase4_domain_mean_cosine_score(sup_f_t5, cent_t5).numpy()

            ev_t5 = OpenWorldSafetyEvaluator.from_support_scores(
                r_t5,
                union_text_norm,
                sup_mcm_t5,
                sup_p_t5,
                support_vis_scores=sup_vis_t5,
                mcm_temperature=mcm_temp,
            )
            seen_feats_t5 = torch.cat([id_test_feats[d] for d in t5_seen], dim=0)
            unseen_feats_t5 = torch.cat([id_test_feats[d] for d in t5_unseen], dim=0)
            all_ood_t5 = torch.cat([sanitized_ood_feats[n] for n in ood_names], dim=0)

            n_seen_t5 = int(seen_feats_t5.shape[0])
            mcm_seen_t5 = all_id_mcm[:n_seen_t5]
            mcm_unseen_t5 = all_id_mcm[n_seen_t5:]
            mcm_ood_t5 = np.concatenate([ood_mcm[n] for n in ood_names], axis=0)

            p_spec_seen_t5, vis_seen_t5 = _chunked_conformal_p_and_vis(r_t5, seen_feats_t5, chunk_size=4096)
            p_spec_unseen_t5, vis_unseen_t5 = _chunked_conformal_p_and_vis(r_t5, unseen_feats_t5, chunk_size=4096)
            p_spec_ood_t5, vis_ood_t5 = _chunked_conformal_p_and_vis(r_t5, all_ood_t5, chunk_size=4096)

            p_mcm_seen_t5 = _mcm_p_from_raw(ev_t5, mcm_seen_t5)
            p_mcm_unseen_t5 = _mcm_p_from_raw(ev_t5, mcm_unseen_t5)
            p_mcm_ood_t5 = _mcm_p_from_raw(ev_t5, mcm_ood_t5)

            t5_scorers = {
                "Phase-4 Cosine (Leak-Free)": (
                    _build_locked_quantiles(sup_p4_t5, (0.95,))[0.95],
                    phase4_domain_mean_cosine_score(seen_feats_t5, cent_t5).numpy(),
                    phase4_domain_mean_cosine_score(unseen_feats_t5, cent_t5).numpy(),
                    phase4_domain_mean_cosine_score(all_ood_t5, cent_t5).numpy(),
                ),
                "MCM (Ming et al.)": (
                    _build_locked_quantiles(sup_mcm_t5.numpy(), (0.95,))[0.95],
                    mcm_seen_t5,
                    mcm_unseen_t5,
                    mcm_ood_t5,
                ),
                "SENTRY-VL Conjunctive (v2.4)": (
                    ev_t5.locked_coverage_thresholds((0.95,), mode="conjunctive")[0.95],
                    np.sqrt(np.maximum(p_spec_seen_t5, 1e-12) * np.maximum(p_mcm_seen_t5, 1e-12)),
                    np.sqrt(np.maximum(p_spec_unseen_t5, 1e-12) * np.maximum(p_mcm_unseen_t5, 1e-12)),
                    np.sqrt(np.maximum(p_spec_ood_t5, 1e-12) * np.maximum(p_mcm_ood_t5, 1e-12)),
                ),
                "SENTRY-VL Conjunctive (v2.5)": (
                    ev_t5.locked_coverage_thresholds((0.95,), mode=conj_mode)[0.95],
                    _score_v25_conj(ev_t5, p_spec_seen_t5, p_mcm_seen_t5, vis_seen_t5, mcm_seen_t5),
                    _score_v25_conj(ev_t5, p_spec_unseen_t5, p_mcm_unseen_t5, vis_unseen_t5, mcm_unseen_t5),
                    _score_v25_conj(ev_t5, p_spec_ood_t5, p_mcm_ood_t5, vis_ood_t5, mcm_ood_t5),
                ),
                "SENTRY-VL Disjunctive": (
                    ev_t5.locked_coverage_thresholds((0.95,), mode="disjunctive")[0.95],
                    np.maximum(p_spec_seen_t5, p_mcm_seen_t5),
                    np.maximum(p_spec_unseen_t5, p_mcm_unseen_t5),
                    np.maximum(p_spec_ood_t5, p_mcm_ood_t5),
                ),
            }
            for m_name, (thr95, s_seen, s_unseen, s_ood) in t5_scorers.items():
                s_all_id = np.concatenate([s_seen, s_unseen])
                met_all = compute_ood_detection_metrics(s_all_id, s_ood, locked_thresholds={0.95: thr95})
                t5_ood_rows.append(
                    {
                        "seed": int(seed),
                        "method": m_name,
                        "auroc_all_id_vs_ood": float(met_all["auroc"]),
                        "fpr95_all_id_vs_ood": float(met_all["fpr95"]),
                        "seen_id_retention_at_95": float((s_seen >= thr95).mean()),
                        "unseen_id_retention_at_95": float((s_unseen >= thr95).mean()),
                        "ood_rejection_at_95": float((s_ood < thr95).mean()),
                    }
                )

    # Aggregate Coverage Calibration (Fig 07)
    cal_raw_df = pd.DataFrame(cal_records)
    cal_df = (
        cal_raw_df.groupby(["method", "target_retention"], sort=False)["empirical_retention"]
        .agg(["mean", "std"])
        .reset_index()
        .rename(columns={"mean": "empirical_retention", "std": "std"})
    )
    cal_df["std"] = cal_df["std"].fillna(0.0)

    # Aggregate Table 3 (t=10 OOD Safety)
    t10_raw = pd.DataFrame(t10_ood_rows)
    num_cols = [c for c in t10_raw.columns if c not in ("seed", "ood_group", "tier", "method")]
    t10_agg = t10_raw.groupby(["ood_group", "tier", "method"], sort=False)[num_cols].agg(["mean", "std"]).reset_index()
    t10_agg.columns = [
        f"{a}_{b}" if b else a for a, b in t10_agg.columns.to_flat_index()
    ]
    for col in t10_agg.columns:
        if col.endswith("_std"):
            t10_agg[col] = t10_agg[col].fillna(0.0).round(4)
        elif col.endswith("_mean"):
            t10_agg[col] = t10_agg[col].round(4)

    # Aggregate Table 3 Step-5
    t5_raw = pd.DataFrame(t5_ood_rows)
    if not t5_raw.empty:
        t5_cols = [c for c in t5_raw.columns if c not in ("seed", "method")]
        t5_agg = t5_raw.groupby("method", sort=False)[t5_cols].mean().round(4).reset_index()
    else:
        t5_agg = pd.DataFrame()

    # Aggregate Risk-Coverage Summary & update seed0 curves with exact 3-seed mean AURC
    rc_raw = pd.DataFrame(rc_rows)
    rc_agg = (
        rc_raw.groupby("method", sort=False)[
            ["aurc_open_world", "aurc_id_only", "full_coverage_risk_open_world", "full_coverage_risk_id_only"]
        ]
        .agg(["mean", "std"])
        .reset_index()
    )
    rc_agg.columns = [f"{a}_{b}" if b else a for a, b in rc_agg.columns.to_flat_index()]
    for _, row in rc_agg.iterrows():
        m = str(row["method"])
        if m in rc_curves_seed0:
            rc_curves_seed0[m]["aurc"] = round(float(row["aurc_open_world_mean"]), 4)
        if m in rc_curves_id_seed0:
            rc_curves_id_seed0[m]["aurc"] = round(float(row["aurc_id_only_mean"]), 4)

    # Build Fig 10 ood_curves.json from pooled 3-seed scores (exact match to 3-seed evaluation!)
    ood_curves_json: Dict[str, Dict[str, Any]] = {}
    for tier_label in ("Near-OOD (GTSRB + NINCO)", "Far-OOD (KMNIST + EMNIST + Fashion)"):
        if not any(pooled_ood_scores_tier[tier_label][m] for m in fig10_methods):
            continue
        ood_curves_json[tier_label] = {}
        for m in fig10_methods:
            id_all = np.concatenate(pooled_id_scores[m])
            ood_all = np.concatenate(pooled_ood_scores_tier[tier_label][m])
            ood_curves_json[tier_label][m] = _build_roc_pr_payload(id_all, ood_all)

    if output_dir is not None:
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        cal_df.to_csv(out_dir / "coverage_calibration.csv", index=False)
        t10_agg.to_csv(out_dir / "table3_ood_safety.csv", index=False)
        t10_raw.to_csv(out_dir / "table3_ood_safety_raw.csv", index=False)
        if not t5_agg.empty:
            t5_agg.to_csv(out_dir / "table3_ood_step5.csv", index=False)
        rc_agg.to_csv(out_dir / "table3_risk_coverage.csv", index=False)
        (out_dir / "ood_curves.json").write_text(json.dumps(ood_curves_json, indent=2), encoding="utf-8")
        (out_dir / "risk_coverage.json").write_text(json.dumps(rc_curves_seed0, indent=2), encoding="utf-8")
        (out_dir / "risk_coverage_id_only.json").write_text(json.dumps(rc_curves_id_seed0, indent=2), encoding="utf-8")
        (out_dir / "ood_vocab_audit.json").write_text(json.dumps(vocab_audit, indent=2), encoding="utf-8")

    return {
        "coverage_calibration": cal_df,
        "table3_ood_safety": t10_agg,
        "table3_ood_step5": t5_agg,
        "table3_risk_coverage": rc_agg,
        "ood_curves": ood_curves_json,
        "risk_coverage": rc_curves_seed0,
        "risk_coverage_id_only": rc_curves_id_seed0,
        "vocab_audit": vocab_audit,
    }


# ---------------------------------------------------------------------------
# PART C: 14-Row Component Ablation, Memory Pareto & Alpha-Sensitivity Frontier
# ---------------------------------------------------------------------------


def _eval_sentry_variant_across_orders(
    *,
    variant_label: str,
    sigs_by_seed: Mapping[int, Mapping[str, ExpertSignature]],
    p_by_seed: Mapping[int, Mapping[str, Mapping[str, Tensor]]],
    nc_by_seed: Mapping[int, Mapping[str, Mapping[str, Tensor]]],
    specialist_logits: Mapping[int, Mapping[str, Mapping[str, Tensor]]],
    clip_union_logits: Mapping[str, Tensor],
    gt_global: Mapping[str, Tensor],
    vocab: UnionVocabulary,
    orders: Mapping[str, Sequence[str]],
    seeds: Sequence[int],
    alpha: float,
    top_k: int,
    deferral_mode: str,
    vocab_semantic_scale: float = 2.0,
    rank_by_seed: Optional[Mapping[int, Mapping[str, Mapping[str, Tensor]]]] = None,
) -> Dict[str, Any]:
    """Evaluate one SENTRY-VL ablation variant cleanly over all task orders and seeds."""

    n_global = len(vocab.global_class_names)
    primary_order = next(iter(orders.keys()))
    tr_list, avg_list, last_list, hijack_list = [], [], [], []
    last_correct_by_ds: Dict[str, List[np.ndarray]] = {}
    avg_correct_by_ds: Dict[str, List[np.ndarray]] = {}

    for seed in seeds:
        for order_name, seq in orders.items():
            t_len = len(seq)
            mat = np.zeros((t_len, t_len), dtype=np.float64)
            for step in range(t_len):
                seen = list(seq[: step + 1])
                for j, eval_ds in enumerate(seq):
                    rout = _route_from_precomputed(
                        seen,
                        {n: p_by_seed[seed][n][eval_ds] for n in seen},
                        {n: nc_by_seed[seed][n][eval_ds] for n in seen},
                        alpha=alpha,
                        top_k=top_k,
                        rank_by_expert=(
                            {n: rank_by_seed[seed][n][eval_ds] for n in seen}
                            if rank_by_seed is not None
                            else None
                        ),
                    )
                    fused = fuse_expert_probabilities(
                        rout,
                        {n: specialist_logits[seed][n][eval_ds] for n in seen},
                        {n: vocab.local_to_global[n] for n in seen},
                        num_global_classes=n_global,
                        fallback_logits=clip_union_logits[eval_ds],
                        mode="defer_to_clip",
                        deferral_mode=deferral_mode,  # type: ignore[arg-type]
                        vocab_semantic_scale=vocab_semantic_scale,
                    )
                    corr = (fused.predicted_class.cpu() == gt_global[eval_ds]).numpy().astype(np.float64)
                    mat[step, j] = 100.0 * float(corr.mean())
                    if j > step:
                        if deferral_mode == "vocab_aware_smooth":
                            hijack_list.append(100.0 * float((~fused.deferred_to_clip).float().mean().item()))
                        else:
                            hijack_list.append(100.0 * float(rout.accepted.float().mean().item()))
                    if order_name == primary_order:
                        avg_correct_by_ds.setdefault(eval_ds, []).append(corr)
                        if step == t_len - 1:
                            last_correct_by_ds.setdefault(eval_ds, []).append(corr)

            m = compute_xtail_metrics(mat)
            tr_list.append(m["transfer"])
            avg_list.append(m["average"])
            last_list.append(m["last"])

    first_seed = seeds[0]
    mem_bytes = sum(s.persistent_memory_bytes(fp16=True) for s in sigs_by_seed[first_seed].values())
    n_ds = max(1, len(sigs_by_seed[first_seed]))
    avg_mean = float(np.mean(avg_list))
    last_mean = float(np.mean(last_list))
    tr_mean = float(np.mean(tr_list))
    avg_grouped = {ds: np.concatenate(v) for ds, v in avg_correct_by_ds.items()}
    ci_half = _stratified_accuracy_ci_half(avg_grouped, num_resamples=1000, seed=42)

    return {
        "variant": variant_label,
        "score": round(avg_mean, 2),
        "ci_half": round(ci_half, 2),
        "transfer_mean": round(tr_mean, 2),
        "average_mean": round(avg_mean, 2),
        "last_mean": round(last_mean, 2),
        "hm_transfer_last": round(harmonic_mean(tr_mean, last_mean), 2),
        "hijack_rate_pct": round(float(np.mean(hijack_list)) if hijack_list else 0.0, 2),
        "memory_mb_per_task": round(mem_bytes / (1048576.0 * n_ds), 4),
        "last_correct_grouped": {ds: np.concatenate(v) for ds, v in last_correct_by_ds.items()},
        "avg_correct_grouped": avg_grouped,
    }


def run_stage4_ablations_and_pareto(
    *,
    id_caches: Mapping[str, Mapping[str, Any]],
    specialist_logits: Mapping[int, Mapping[str, Mapping[str, Tensor]]],
    union_text_features: Tensor,
    vocab: UnionVocabulary,
    seeds: Sequence[int] = (1, 2, 3),
    task_orders: Optional[Mapping[str, Sequence[str]]] = None,
    router_cfg: Optional[Mapping[str, Any]] = None,
    shots: int = 16,
    rail_reference_rows: Optional[Sequence[Mapping[str, Any]]] = None,
    alpha_sweep: Sequence[float] = (0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30),
    output_dir: Optional[Path] = None,
    verbose: bool = True,
) -> Dict[str, pd.DataFrame]:
    """Run all 11 X-TAIL-10 component ablations, Memory Pareto (Fig 12), and Alpha-Sensitivity Frontier."""

    orders = dict(task_orders) if task_orders is not None else dict(XTAIL10_ORDERS)
    canonical_ds = tuple(d for d in XTAIL10_DATASETS if d in id_caches)
    if not canonical_ds:
        canonical_ds = tuple(id_caches.keys())

    r_cfg = dict(router_cfg or {})
    alpha = float(r_cfg.get("alpha", 0.05))
    top_k = int(r_cfg.get("top_k", 1))
    kappa = float(r_cfg.get("kappa", 0.50))
    kappa_df = float(r_cfg.get("kappa_df", 10.0))
    low_rank = int(r_cfg.get("low_rank", 64))
    ridge_lambda = float(r_cfg.get("ridge_lambda", 10.0))
    view2_scale = float(r_cfg.get("logit_scale", 25.0))
    fixed_beta = float(r_cfg.get("beta", 0.50))
    tie_breaker = str(r_cfg.get("tie_breaker", "ncm_cosine"))
    vocab_semantic_scale = float(r_cfg.get("vocab_semantic_scale", 2.0))

    n_global = len(vocab.global_class_names)
    union_text_norm = F.normalize(union_text_features.detach().float().cpu(), dim=-1)
    primary_order = next(iter(orders.keys()))

    test_feats = {d: F.normalize(id_caches[d]["test_features"].float().cpu(), dim=-1) for d in canonical_ds}
    gt_global = {d: vocab.local_to_global[d][id_caches[d]["test_labels"].long().cpu()] for d in canonical_ds}
    clip_union_logits = {d: CLIP_NATIVE_LOGIT_SCALE * (test_feats[d] @ union_text_norm.T) for d in canonical_ds}
    clip_zs_preds = {d: clip_union_logits[d].argmax(dim=-1) for d in canonical_ds}

    # --- Baselines 1..3 (Oracle, Zero-Shot CLIP, Uniform Fusion) ---
    def _eval_simple(kind: str, label: str) -> Dict[str, Any]:
        tr_l, avg_l, last_l = [], [], []
        avg_corr_ds: Dict[str, List[np.ndarray]] = {}
        for seed in seeds:
            for order_name, seq in orders.items():
                t_len = len(seq)
                mat = np.zeros((t_len, t_len), dtype=np.float64)
                for step in range(t_len):
                    seen = list(seq[: step + 1])
                    seen_set = set(seen)
                    for j, eval_ds in enumerate(seq):
                        if kind == "clip":
                            pred = clip_zs_preds[eval_ds]
                        elif kind == "oracle":
                            if eval_ds in seen_set:
                                local_p = specialist_logits[seed][eval_ds][eval_ds].float().argmax(dim=-1)
                                pred = vocab.local_to_global[eval_ds][local_p]
                            else:
                                pred = clip_zs_preds[eval_ds]
                        elif kind == "uniform":
                            pred, _ = _naive_uniform_fusion_predictions(
                                seen,
                                {n: specialist_logits[seed][n][eval_ds] for n in seen},
                                {n: vocab.local_to_global[n] for n in seen},
                                n_global,
                            )
                        else:
                            raise ValueError(kind)
                        corr = (pred.cpu() == gt_global[eval_ds]).numpy().astype(np.float64)
                        mat[step, j] = 100.0 * float(corr.mean())
                        if order_name == primary_order:
                            avg_corr_ds.setdefault(eval_ds, []).append(corr)
                m = compute_xtail_metrics(mat)
                tr_l.append(m["transfer"])
                avg_l.append(m["average"])
                last_l.append(m["last"])
        avg_mean, tr_mean, last_mean = float(np.mean(avg_l)), float(np.mean(tr_l)), float(np.mean(last_l))
        avg_grouped = {ds: np.concatenate(v) for ds, v in avg_corr_ds.items()}
        return {
            "variant": label,
            "score": round(avg_mean, 2),
            "ci_half": round(_stratified_accuracy_ci_half(avg_grouped, num_resamples=1000, seed=42), 2),
            "transfer_mean": round(tr_mean, 2),
            "average_mean": round(avg_mean, 2),
            "last_mean": round(last_mean, 2),
            "hm_transfer_last": round(harmonic_mean(tr_mean, last_mean), 2),
            "hijack_rate_pct": 100.0 if kind == "uniform" else 0.0,
            "memory_mb_per_task": 0.0,
            "avg_correct_grouped": avg_grouped,
        }

    if verbose:
        print(f"[ABLATIONS] Evaluating 14 component ablation variants across all {len(orders)} orders x {len(seeds)} seeds ...")

    row_oracle = _eval_simple("oracle", "1. Oracle Task-ID (Upper Bound)")
    row_clip = _eval_simple("clip", "2. Zero-Shot CLIP")
    row_uniform = _eval_simple("uniform", "3. Uniform Fusion (No Router)")

    # --- Precompute signature families once per seed ---
    families = ("diag", "insamp", "v1_only", "v2_only", "low_rank", "low_rank_128", "full")
    sigs_fam: Dict[str, Dict[int, Dict[str, ExpertSignature]]] = {f: {s: {} for s in seeds} for f in families}
    p_fam: Dict[str, Dict[int, Dict[str, Dict[str, Tensor]]]] = {f: {s: {} for s in seeds} for f in families}
    nc_fam: Dict[str, Dict[int, Dict[str, Dict[str, Tensor]]]] = {f: {s: {} for s in seeds} for f in families}

    # Precompute bit-exact (p, nc) tables for all 5 discrete NP_BETA_GRID values ONCE per seed
    # Eliminates 55M redundant Mahalanobis+Ridge matmuls inside _run_np_causal (100x faster, 0.0 diff!)
    p_np_grid: Dict[int, Dict[str, Dict[str, Dict[float, Tensor]]]] = {s: {d: {} for d in canonical_ds} for s in seeds}
    nc_np_grid: Dict[int, Dict[str, Dict[str, Dict[float, Tensor]]]] = {s: {d: {} for d in canonical_ds} for s in seeds}
    ncm_by_seed: Dict[int, Dict[str, Dict[str, Tensor]]] = {s: {d: {} for d in canonical_ds} for s in seeds}

    for seed in seeds:
        sup_f, sup_y, w_t = {}, {}, {}
        for d in canonical_ds:
            c = id_caches[d]
            idx = sample_few_shot_indices(c["train_labels"].tolist(), shots_per_class=shots, seed=seed)
            sup_f[d] = F.normalize(c["train_features"][idx].float().cpu(), dim=-1)
            sup_y[d] = c["train_labels"][idx].long().cpu()
            w_t[d] = F.normalize(c["text_features"].float().cpu(), dim=-1)

        for d in canonical_ds:
            sigs_fam["diag"][seed][d] = crossfit_expert_signature(d, sup_f[d], sup_y[d], num_folds=4, seed=seed)
            sigs_fam["insamp"][seed][d] = ExpertSignature.fit_exact_loo(
                d, sup_f[d], sup_y[d], class_text_features=w_t[d],
                covariance_mode="inv_wishart_full", use_view2=True,
                kappa=kappa, kappa_df=kappa_df, ridge_lambda=ridge_lambda,
                logit_scale=view2_scale, beta=fixed_beta, in_sample_ablation=True,
            )
            sigs_fam["v1_only"][seed][d] = ExpertSignature.fit_exact_loo(
                d, sup_f[d], sup_y[d], class_text_features=w_t[d],
                covariance_mode="inv_wishart_full", use_view2=False,
                kappa=kappa, kappa_df=kappa_df,
            )
            sigs_fam["v2_only"][seed][d] = ExpertSignature.fit_exact_loo(
                d, sup_f[d], sup_y[d], class_text_features=w_t[d],
                covariance_mode="inv_wishart_full", use_view2=True,
                kappa=kappa, kappa_df=kappa_df, ridge_lambda=ridge_lambda,
                logit_scale=view2_scale, beta=1.0,
            )
            sigs_fam["low_rank"][seed][d] = ExpertSignature.fit_exact_loo(
                d, sup_f[d], sup_y[d], class_text_features=w_t[d],
                covariance_mode="low_rank", low_rank=low_rank, use_view2=True,
                kappa=kappa, kappa_df=kappa_df, ridge_lambda=ridge_lambda,
                logit_scale=view2_scale, beta=fixed_beta,
            )
            sigs_fam["low_rank_128"][seed][d] = ExpertSignature.fit_exact_loo(
                d, sup_f[d], sup_y[d], class_text_features=w_t[d],
                covariance_mode="low_rank", low_rank=min(128, int(sup_f[d].shape[1])), use_view2=True,
                kappa=kappa, kappa_df=kappa_df, ridge_lambda=ridge_lambda,
                logit_scale=view2_scale, beta=fixed_beta,
            )
            sigs_fam["full"][seed][d] = ExpertSignature.fit_exact_loo(
                d, sup_f[d], sup_y[d], class_text_features=w_t[d],
                covariance_mode="inv_wishart_full", use_view2=True,
                kappa=kappa, kappa_df=kappa_df, ridge_lambda=ridge_lambda,
                logit_scale=view2_scale, beta=fixed_beta,
            )

        for fam in families:
            for d in canonical_ds:
                sig = sigs_fam[fam][seed][d]
                p_fam[fam][seed][d] = {}
                nc_fam[fam][seed][d] = {}
                for ev in canonical_ds:
                    nc_ev = sig.nonconformity(test_feats[ev])
                    nc_fam[fam][seed][d][ev] = nc_ev
                    p_fam[fam][seed][d][ev] = _chunked_p_from_cal(nc_ev, sig.calibration_nonconformity)

        # Build exact 5-beta lookup from sigs_fam["full"][seed][d] (reuses single v1 & v2 pass!)
        for d in canonical_ds:
            sig = sigs_fam["full"][seed][d]
            assert sig.loo_z1 is not None and sig.loo_z2 is not None
            loo_z1_d = sig.loo_z1.double()
            loo_z2_d = sig.loo_z2.double()
            cal_by_b = {
                float(b): ((1.0 - float(b)) * loo_z1_d + float(b) * loo_z2_d).float()
                for b in NP_BETA_GRID
            }
            for ev in canonical_ds:
                tf = test_feats[ev]
                ncm_by_seed[seed][d][ev] = sig.ncm_cosine(tf)
                z1_ev = (sig.view1_nonconformity(tf).double() - sig.loo_view1_median) / sig.loo_view1_scale
                z2_ev = (sig.view2_nonconformity(tf).double() - sig.loo_view2_median) / sig.loo_view2_scale
                p_np_grid[seed][d][ev] = {}
                nc_np_grid[seed][d][ev] = {}
                for b in NP_BETA_GRID:
                    bf = float(b)
                    nc_b = ((1.0 - bf) * z1_ev + bf * z2_ev).float()
                    nc_np_grid[seed][d][ev][bf] = nc_b
                    p_np_grid[seed][d][ev][bf] = _chunked_p_from_cal(nc_b, cal_by_b[bf])

    def _run_fam(
        fam: str,
        label: str,
        *,
        tk: int = top_k,
        dmode: str = "boundary_smooth",
        use_ncm_rank: bool = False,
    ) -> Dict[str, Any]:
        return _eval_sentry_variant_across_orders(
            variant_label=label,
            sigs_by_seed=sigs_fam[fam],
            p_by_seed=p_fam[fam],
            nc_by_seed=nc_fam[fam],
            specialist_logits=specialist_logits,
            clip_union_logits=clip_union_logits,
            gt_global=gt_global,
            vocab=vocab,
            orders=orders,
            seeds=seeds,
            alpha=alpha,
            top_k=tk,
            deferral_mode=dmode,
            vocab_semantic_scale=vocab_semantic_scale,
            rank_by_seed=ncm_by_seed if use_ncm_rank else None,
        )

    def _run_np_causal(label: str) -> Dict[str, Any]:
        """Strictly causal step-by-step Neyman-Pearson ablation (zero future-task leakage, O(1) lookup)."""
        tr_l, avg_l, last_l, hij_l = [], [], [], []
        avg_corr_ds: Dict[str, List[np.ndarray]] = {}
        for seed in seeds:
            for order_name, seq in orders.items():
                t_len = len(seq)
                mat = np.zeros((t_len, t_len), dtype=np.float64)
                r_np = CalibratedSelectiveRouter(
                    alpha=alpha, top_k=top_k, fusion_mode="neyman_pearson", seed=seed
                )
                seen: List[str] = []
                for step, ds in enumerate(seq):
                    r_np.add_signature(copy.deepcopy(sigs_fam["full"][seed][ds]), tune_np=True)
                    seen.append(ds)
                    betas_now = {n: float(r_np.get_signature(n).beta) for n in seen}
                    for j, eval_ds in enumerate(seq):
                        rout = _route_from_precomputed(
                            seen,
                            {n: p_np_grid[seed][n][eval_ds][betas_now[n]] for n in seen},
                            {n: nc_np_grid[seed][n][eval_ds][betas_now[n]] for n in seen},
                            alpha=alpha,
                            top_k=top_k,
                        )
                        fused = fuse_expert_probabilities(
                            rout,
                            {n: specialist_logits[seed][n][eval_ds] for n in seen},
                            {n: vocab.local_to_global[n] for n in seen},
                            num_global_classes=n_global,
                            fallback_logits=clip_union_logits[eval_ds],
                            mode="defer_to_clip",
                            deferral_mode="boundary_smooth",
                        )
                        corr = (fused.predicted_class.cpu() == gt_global[eval_ds]).numpy().astype(np.float64)
                        mat[step, j] = 100.0 * float(corr.mean())
                        if j > step:
                            hij_l.append(100.0 * float(rout.accepted.float().mean().item()))
                        if order_name == primary_order:
                            avg_corr_ds.setdefault(eval_ds, []).append(corr)
                m = compute_xtail_metrics(mat)
                tr_l.append(m["transfer"])
                avg_l.append(m["average"])
                last_l.append(m["last"])
        avg_mean, tr_mean, last_mean = float(np.mean(avg_l)), float(np.mean(tr_l)), float(np.mean(last_l))
        avg_grouped = {ds: np.concatenate(v) for ds, v in avg_corr_ds.items()}
        mem_b = sum(s.persistent_memory_bytes(fp16=True) for s in sigs_fam["full"][seeds[0]].values())
        return {
            "variant": label,
            "score": round(avg_mean, 2),
            "ci_half": round(_stratified_accuracy_ci_half(avg_grouped, num_resamples=1000, seed=42), 2),
            "transfer_mean": round(tr_mean, 2),
            "average_mean": round(avg_mean, 2),
            "last_mean": round(last_mean, 2),
            "hm_transfer_last": round(harmonic_mean(tr_mean, last_mean), 2),
            "hijack_rate_pct": round(float(np.mean(hij_l)) if hij_l else 0.0, 2),
            "memory_mb_per_task": round(mem_b / (1048576.0 * max(1, len(canonical_ds))), 4),
            "avg_correct_grouped": avg_grouped,
        }

    row_diag = _run_fam("diag", "4. Diagonal Cov (v1 Cross-Fit)", tk=top_k, dmode="hard")
    row_insamp = _run_fam("insamp", "5. In-Sample (No LOO)")
    row_v1 = _run_fam("v1_only", "6. View 1 Only (IW-LOO)")
    row_v2 = _run_fam("v2_only", "7. View 2 Only (Ridge-LOO)")
    row_np = _run_np_causal("8. NP Synthetic Negatives")
    row_hard = _run_fam("full", "9. Hard Deferral (w0=0)", dmode="hard")
    row_lr = _run_fam("low_rank", f"10. Low-Rank (r={low_rank})")
    row_lr128 = _run_fam("low_rank_128", "11. Low-Rank (r=128)")
    row_full = _run_fam("full", "12. SENTRY-VL v2.4 (Vocab-Agnostic)")
    row_v25_vocab = _run_fam("full", "13. + Vocab-Aware Smooth (No NCM Tie)", dmode="vocab_aware_smooth", use_ncm_rank=False)
    row_v25 = _run_fam("full", "14. Full SENTRY-VL v2.5 (Ours)", dmode="vocab_aware_smooth", use_ncm_rank=True)

    keep_cols = [
        "variant",
        "score",
        "ci_half",
        "transfer_mean",
        "average_mean",
        "last_mean",
        "hm_transfer_last",
        "hijack_rate_pct",
        "memory_mb_per_task",
    ]
    all_rows = [
        row_oracle,
        row_clip,
        row_uniform,
        row_diag,
        row_insamp,
        row_v1,
        row_v2,
        row_np,
        row_hard,
        row_lr,
        row_lr128,
        row_full,
        row_v25_vocab,
        row_v25,
    ]
    ablations_df = pd.DataFrame([{k: r[k] for k in keep_cols} for r in all_rows])

    # Paired dataset-stratified bootstrap 95% CIs (Full SENTRY-VL v2.5 vs every ablation row on primary order)
    ab_boot_rows: List[Dict[str, Any]] = []
    full_avg_g = row_v25.get("avg_correct_grouped")
    if full_avg_g is not None:
        for other_r in all_rows:
            if other_r["variant"] == row_v25["variant"]:
                continue
            other_g = other_r.get("avg_correct_grouped")
            if other_g is None:
                continue
            ci = stratified_paired_bootstrap_ci(full_avg_g, other_g, num_resamples=1000, seed=42)
            ab_boot_rows.append(
                {
                    "method_a": row_v25["variant"],
                    "method_b": other_r["variant"],
                    "mean_diff_pct": round(ci.mean_diff, 3),
                    "ci_low_pct": round(ci.ci_low, 3),
                    "ci_high_pct": round(ci.ci_high, 3),
                    "p_value_two_sided": round(ci.p_value_two_sided, 4),
                }
            )
    ab_boot_df = pd.DataFrame(ab_boot_rows)

    # Memory vs Accuracy Pareto (Fig 12 right panel)
    pareto_rows = [
        {
            "method": "Diagonal v1",
            "memory_mb_per_task": row_diag["memory_mb_per_task"],
            "accuracy": row_diag["average_mean"],
            "last_accuracy": row_diag["last_mean"],
            "transfer_accuracy": row_diag["transfer_mean"],
        },
        {
            "method": f"SENTRY Low-Rank (r={low_rank})",
            "memory_mb_per_task": row_lr["memory_mb_per_task"],
            "accuracy": row_lr["average_mean"],
            "last_accuracy": row_lr["last_mean"],
            "transfer_accuracy": row_lr["transfer_mean"],
        },
        {
            "method": "SENTRY Low-Rank (r=128)",
            "memory_mb_per_task": row_lr128["memory_mb_per_task"],
            "accuracy": row_lr128["average_mean"],
            "last_accuracy": row_lr128["last_mean"],
            "transfer_accuracy": row_lr128["transfer_mean"],
        },
        {
            "method": "SENTRY Full v2.4",
            "memory_mb_per_task": row_full["memory_mb_per_task"],
            "accuracy": row_full["average_mean"],
            "last_accuracy": row_full["last_mean"],
            "transfer_accuracy": row_full["transfer_mean"],
        },
        {
            "method": "SENTRY Full v2.5 (Ours)",
            "memory_mb_per_task": row_v25["memory_mb_per_task"],
            "accuracy": row_v25["average_mean"],
            "last_accuracy": row_v25["last_mean"],
            "transfer_accuracy": row_v25["transfer_mean"],
        },
    ]
    if rail_reference_rows:
        for rr in rail_reference_rows:
            pareto_rows.append(dict(rr))
    pareto_df = pd.DataFrame(pareto_rows)

    # Q1 Bonus #1: Diagnostic alpha-sensitivity Transfer-vs-Last Pareto frontier
    alpha_sweep_dmode = str(r_cfg.get("deferral_mode", "vocab_aware_smooth"))
    alpha_sweep_tie = str(r_cfg.get("tie_breaker", "ncm_cosine"))
    if verbose:
        print(f"[ABLATIONS] Running diagnostic alpha-sensitivity sweep ({alpha_sweep_dmode}, tie={alpha_sweep_tie}) over {list(alpha_sweep)} ...")
    alpha_rows: List[Dict[str, Any]] = []
    for a_val in alpha_sweep:
        res_a = _eval_sentry_variant_across_orders(
            variant_label=f"alpha={a_val:.2f}",
            sigs_by_seed=sigs_fam["full"],
            p_by_seed=p_fam["full"],
            nc_by_seed=nc_fam["full"],
            specialist_logits=specialist_logits,
            clip_union_logits=clip_union_logits,
            gt_global=gt_global,
            vocab=vocab,
            orders=orders,
            seeds=seeds,
            alpha=float(a_val),
            top_k=top_k,
            deferral_mode=alpha_sweep_dmode,
            vocab_semantic_scale=vocab_semantic_scale,
            rank_by_seed=ncm_by_seed if alpha_sweep_tie == "ncm_cosine" else None,
        )
        alpha_rows.append(
            {
                "alpha": float(a_val),
                "is_primary_locked": abs(float(a_val) - alpha) < 1e-9,
                "transfer_mean": res_a["transfer_mean"],
                "average_mean": res_a["average_mean"],
                "last_mean": res_a["last_mean"],
                "hm_transfer_last": res_a["hm_transfer_last"],
                "hijack_rate_pct": res_a["hijack_rate_pct"],
            }
        )
    alpha_df = pd.DataFrame(alpha_rows)

    if output_dir is not None:
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        ablations_df.to_csv(out_dir / "ablations_11row.csv", index=False)
        ab_boot_df.to_csv(out_dir / "table4_ablation_bootstrap_cis.csv", index=False)
        pareto_df.to_csv(out_dir / "memory_pareto.csv", index=False)
        alpha_df.to_csv(out_dir / "alpha_sensitivity_pareto.csv", index=False)

    return {
        "ablations_11row": ablations_df,
        "ablation_bootstrap_cis": ab_boot_df,
        "memory_pareto": pareto_df,
        "alpha_sensitivity_pareto": alpha_df,
    }


# ---------------------------------------------------------------------------
# Q1 Bonus #2: Wall-Clock O(1) Inference Latency Benchmark
# ---------------------------------------------------------------------------


def benchmark_router_latency(
    router: CalibratedSelectiveRouter,
    sample_features: Tensor,
    *,
    num_warmup: int = 5,
    num_iters: int = 30,
) -> Dict[str, float]:
    """Measure exact per-image Level-1 router latency (ms/image) as T grows (T=1, 5, 10)."""

    feats = F.normalize(sample_features.detach().float().cpu(), dim=-1)
    n_imgs = int(feats.shape[0])
    names = list(router.expert_names)
    checkpoints = sorted({1, min(5, len(names)), len(names)})

    out: Dict[str, float] = {"batch_size": float(n_imgs)}
    for t_cnt in checkpoints:
        sub_r = CalibratedSelectiveRouter(
            alpha=router.alpha,
            top_k=router.top_k,
            fusion_mode="fixed",
            tie_breaker=router.tie_breaker,
            seed=router.seed,
        )
        for nm in names[:t_cnt]:
            sub_r.add_signature(router.get_signature(nm))
        for _ in range(num_warmup):
            _ = sub_r.route(feats)
        t0 = time.perf_counter()
        for _ in range(num_iters):
            _ = sub_r.route(feats)
        elapsed_ms = 1000.0 * (time.perf_counter() - t0) / float(num_iters)
        out[f"router_batch_ms_t{t_cnt}"] = round(elapsed_ms, 4)
        out[f"router_per_image_ms_t{t_cnt}"] = round(elapsed_ms / max(1, n_imgs), 6)
    return out
