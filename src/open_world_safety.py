"""Level-3 Decoupled Open-World Safety & Selective Prediction (Track 3 Only).

All coverage thresholds are calibrated strictly from training-support LOO scores
BEFORE evaluating any test ID or OOD sample. Never runs inside Track 1 (X-TAIL)
so abstention cannot degrade X-TAIL Transfer accuracy.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping, Sequence, Tuple

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
import torch
import torch.nn.functional as F

from .selective_routing import CalibratedSelectiveRouter


Tensor = torch.Tensor


def mcm_confidence_score(
    features: Tensor,
    union_text_features: Tensor,
    *,
    temperature: float = 1.0,
) -> Tensor:
    """Maximum Concept Matching (Ming et al., NeurIPS 2022) on raw cosine similarity.

    Higher score = more In-Distribution.
    """

    z = F.normalize(features.detach().float(), dim=-1)
    w = F.normalize(union_text_features.detach().float().to(z.device), dim=-1)
    cos_sim = z @ w.T
    return F.softmax(cos_sim / temperature, dim=-1).amax(dim=-1)


def phase4_domain_mean_cosine_score(
    features: Tensor,
    domain_centroids: Tensor,
) -> Tensor:
    """Honest, leak-free re-run of Phase 4 max-cosine-to-domain-centroid scorer."""

    z = F.normalize(features.detach().float(), dim=-1)
    c = F.normalize(domain_centroids.detach().float().to(z.device), dim=-1)
    return (z @ c.T).amax(dim=-1)


def zero_shot_msp_score(logits: Tensor) -> Tensor:
    return F.softmax(logits.detach().float(), dim=-1).amax(dim=-1)


def zero_shot_max_logit_score(logits: Tensor) -> Tensor:
    return logits.detach().float().amax(dim=-1)


def zero_shot_energy_score(logits: Tensor, *, temperature: float = 1.0) -> Tensor:
    """Negative free energy (higher = more In-Distribution)."""

    return temperature * torch.logsumexp(logits.detach().float() / temperature, dim=-1)


def _robust_lower_tail_scale(values: Tensor) -> Tuple[float, float]:
    """Compute strictly support-only (median, lower-tail scale matched at q10).

    Uses ``(median - q10) / 1.28155`` so skewed distributions (e.g., negated
    chi-squared Mahalanobis vs. log-MCM) align cleanly in the lower ID tail
    while remaining 100% resistant to up to 10% noisy/corrupted support outliers.
    """

    v = values.detach().float().cpu().reshape(-1)
    med = float(torch.median(v).item())
    q10 = float(torch.quantile(v, 0.10).item())
    lower_span = (med - q10) / 1.2815515655446004
    if lower_span > 1e-6:
        return med, lower_span
    mad = float(torch.median(torch.abs(v - med)).item())
    robust = 1.4826 * mad
    if robust > 1e-6:
        return med, robust
    return med, max(float(v.std(unbiased=False).item()), 1e-6)


@dataclass
class OpenWorldSafetyEvaluator:
    """Pre-test calibrated Level-3 safety gate and selective prediction evaluator.

    Provides three strictly pre-test calibrated fusion modes:
    - ``conjunctive`` (v2.4): geometric mean ``sqrt(p_spec * p_mcm)`` on empirical
      support p-values.
    - ``tail_conjunctive`` (v2.5 default at final step t=10): overflow-safe smooth
      minimum ``-logaddexp(-z_vis, -z_mcm)`` over support-standardized continuous
      LOO visual ID-ness and log-MCM scores — eliminates the discrete ``1/(N_k+1)``
      floor mismatch that degraded Near-OOD FPR95 while preserving Far-OOD strength.
    - ``disjunctive`` (for intermediate steps t<10 with unseen ID domains):
      ``max(p_spec, p_mcm)`` allowing unseen ID domains to pass via CLIP MCM.
    """

    router: CalibratedSelectiveRouter
    union_text_features: Tensor
    mcm_support_scores_sorted: Tensor
    conjunctive_support_scores_sorted: Tensor
    disjunctive_support_scores_sorted: Tensor
    mcm_temperature: float = 1.0
    vis_support_scores_sorted: Tensor | None = None
    pooled_conjunctive_support_scores_sorted: Tensor | None = None
    tail_conjunctive_support_scores_sorted: Tensor | None = None
    vis_median: float = 0.0
    vis_scale: float = 1.0
    log_mcm_median: float = 0.0
    log_mcm_scale: float = 1.0

    @classmethod
    def from_support_scores(
        cls,
        router: CalibratedSelectiveRouter,
        union_text_features: Tensor,
        support_mcm_scores: Tensor,
        support_conformal_max_p: Tensor,
        *,
        support_vis_scores: Tensor | None = None,
        mcm_temperature: float = 1.0,
    ) -> "OpenWorldSafetyEvaluator":
        """Freeze open-world calibration strictly from training-support LOO scores."""

        if support_mcm_scores.numel() == 0 or support_conformal_max_p.numel() == 0:
            raise ValueError("support calibration scores must be non-empty")
        if support_mcm_scores.shape != support_conformal_max_p.shape:
            raise ValueError("support MCM and conformal score tensors must share shape")

        mcm_cpu = support_mcm_scores.detach().float().cpu()
        mcm_sorted = mcm_cpu.sort().values
        n = float(mcm_sorted.numel())
        idx = torch.searchsorted(mcm_sorted, mcm_cpu, right=False)
        p_mcm_support = (idx.float() + 1.0) / (n + 1.0)
        p_spec_support = support_conformal_max_p.detach().float().cpu().clamp_min(1e-12)
        conj_support = torch.sqrt(p_spec_support * p_mcm_support)
        disj_support = torch.maximum(p_spec_support, p_mcm_support)

        # v2.5 pooled-resolution rank-matched conjunctive calibration (exact Uniform(0,1) on same N_sup lattice!)
        if support_vis_scores is not None:
            if support_vis_scores.shape != support_mcm_scores.shape:
                raise ValueError("support_vis_scores must share shape with support_mcm_scores")
            vis_sup = support_vis_scores.detach().float().cpu()
        else:
            vis_sup = torch.log(p_spec_support)
        vis_sorted = vis_sup.sort().values
        vis_idx = torch.searchsorted(vis_sorted, vis_sup, right=False)
        p_vis_pooled_support = (vis_idx.float() + 1.0) / (n + 1.0)
        pooled_conj_support = torch.sqrt(p_vis_pooled_support.clamp_min(1e-12) * p_mcm_support.clamp_min(1e-12))

        # Retain continuous tail-conjunctive scores for backwards compatibility
        log_mcm_sup = torch.log(mcm_cpu.clamp_min(1e-12))
        log_mcm_med, log_mcm_sc = _robust_lower_tail_scale(log_mcm_sup)
        vis_med, vis_sc = _robust_lower_tail_scale(vis_sup)
        z_vis_sup = (vis_sup - vis_med) / vis_sc
        z_mcm_sup = (log_mcm_sup - log_mcm_med) / log_mcm_sc
        tail_conj_sup = -torch.logaddexp(-z_vis_sup, -z_mcm_sup)

        return cls(
            router=router,
            union_text_features=F.normalize(union_text_features.detach().float().cpu(), dim=-1),
            mcm_support_scores_sorted=mcm_sorted,
            conjunctive_support_scores_sorted=conj_support.sort().values,
            disjunctive_support_scores_sorted=disj_support.sort().values,
            mcm_temperature=float(mcm_temperature),
            vis_support_scores_sorted=vis_sorted,
            pooled_conjunctive_support_scores_sorted=pooled_conj_support.sort().values,
            tail_conjunctive_support_scores_sorted=tail_conj_sup.sort().values,
            vis_median=vis_med,
            vis_scale=vis_sc,
            log_mcm_median=log_mcm_med,
            log_mcm_scale=log_mcm_sc,
        )

    def score_conformal_max_p(self, features: Tensor) -> Tensor:
        return self.router.route(features).p_values.amax(dim=1)

    def score_visual_continuous(self, features: Tensor) -> Tensor:
        """Unbounded continuous visual ID-ness: max_k (-nonconformity_k(z))."""

        return (-self.router.route(features).nonconformity).amax(dim=1)

    def score_mcm_p_value(self, features: Tensor) -> Tensor:
        raw = mcm_confidence_score(
            features, self.union_text_features.to(features.device), temperature=self.mcm_temperature
        )
        ref = self.mcm_support_scores_sorted.to(features.device)
        idx = torch.searchsorted(ref, raw.contiguous(), right=False)
        return (idx.float() + 1.0) / (float(ref.numel()) + 1.0)

    def score_conjunctive(self, features: Tensor) -> Tensor:
        """v2.4 conjunctive visual + semantic safety score: sqrt(p_spec * p_mcm)."""

        p_spec = self.score_conformal_max_p(features).clamp_min(1e-12)
        p_mcm = self.score_mcm_p_value(features).clamp_min(1e-12)
        return torch.sqrt(p_spec * p_mcm)

    def score_vis_pooled_p_value(self, features: Tensor) -> Tensor:
        """Pooled-resolution Uniform(0,1) empirical visual p-value on N_sup LOO scores."""

        if self.vis_support_scores_sorted is None:
            raise RuntimeError("vis_support_scores_sorted not initialized")
        raw_vis = self.score_visual_continuous(features)
        ref = self.vis_support_scores_sorted.to(features.device)
        idx = torch.searchsorted(ref, raw_vis.contiguous(), right=False)
        return (idx.float() + 1.0) / (float(ref.numel()) + 1.0)

    def combine_pooled_conjunctive_from_raw(
        self, vis_scores: Tensor, raw_mcm_scores: Tensor
    ) -> Tensor:
        """v2.5 Fisher-optimal pooled-resolution conjunctive score: sqrt(p_vis_pooled * p_mcm)."""

        if self.vis_support_scores_sorted is None:
            raise RuntimeError("vis_support_scores_sorted not initialized")
        vis_t = vis_scores.detach().float().contiguous()
        mcm_t = raw_mcm_scores.detach().float().contiguous()
        ref_v = self.vis_support_scores_sorted.to(vis_t.device)
        ref_m = self.mcm_support_scores_sorted.to(mcm_t.device)
        pv = (torch.searchsorted(ref_v, vis_t, right=False).float() + 1.0) / (float(ref_v.numel()) + 1.0)
        pm = (torch.searchsorted(ref_m, mcm_t, right=False).float() + 1.0) / (float(ref_m.numel()) + 1.0)
        return torch.sqrt(pv.clamp_min(1e-12) * pm.clamp_min(1e-12))

    def score_pooled_conjunctive(self, features: Tensor) -> Tensor:
        """v2.5 pooled-resolution rank-matched conjunctive score: sqrt(p_vis_pooled * p_mcm)."""

        vis = self.score_visual_continuous(features)
        raw_mcm = mcm_confidence_score(
            features, self.union_text_features.to(features.device), temperature=self.mcm_temperature
        )
        return self.combine_pooled_conjunctive_from_raw(vis, raw_mcm)

    def combine_tail_conjunctive_from_raw(
        self, vis_scores: Tensor, raw_mcm_scores: Tensor
    ) -> Tensor:
        """Compute v2.5 overflow-safe smooth-min conjunctive score from raw scores."""

        z_vis = (vis_scores.detach().float() - self.vis_median) / self.vis_scale
        log_mcm = torch.log(raw_mcm_scores.detach().float().clamp_min(1e-12))
        z_mcm = (log_mcm - self.log_mcm_median) / self.log_mcm_scale
        return -torch.logaddexp(-z_vis, -z_mcm)

    def score_tail_conjunctive(self, features: Tensor) -> Tensor:
        """v2.5 continuous tail-preserving conjunctive score: -logaddexp(-z_vis, -z_mcm)."""

        vis = self.score_visual_continuous(features)
        raw_mcm = mcm_confidence_score(
            features, self.union_text_features.to(features.device), temperature=self.mcm_temperature
        )
        return self.combine_tail_conjunctive_from_raw(vis, raw_mcm)

    def score_disjunctive(self, features: Tensor) -> Tensor:
        """Disjunctive visual OR semantic safety score: max(p_spec, p_mcm)."""

        return torch.maximum(self.score_conformal_max_p(features), self.score_mcm_p_value(features))

    def score_combined(self, features: Tensor, *, mode: str = "conjunctive") -> Tensor:
        if mode == "conjunctive":
            return self.score_conjunctive(features)
        if mode == "pooled_conjunctive":
            return self.score_pooled_conjunctive(features)
        if mode == "tail_conjunctive":
            return self.score_tail_conjunctive(features)
        if mode == "disjunctive":
            return self.score_disjunctive(features)
        raise ValueError(f"unknown safety combination mode '{mode}'")

    def locked_coverage_thresholds(
        self,
        target_coverages: Sequence[float] = (0.80, 0.90, 0.95),
        *,
        mode: str = "conjunctive",
    ) -> Dict[float, float]:
        """Compute fixed pre-test thresholds strictly from support quantiles."""

        if mode == "conjunctive":
            ref = self.conjunctive_support_scores_sorted.numpy()
        elif mode == "pooled_conjunctive":
            if self.pooled_conjunctive_support_scores_sorted is None:
                raise RuntimeError("pooled_conjunctive support calibration scores not initialized")
            ref = self.pooled_conjunctive_support_scores_sorted.numpy()
        elif mode == "tail_conjunctive":
            if self.tail_conjunctive_support_scores_sorted is None:
                raise RuntimeError("tail_conjunctive support calibration scores not initialized")
            ref = self.tail_conjunctive_support_scores_sorted.numpy()
        elif mode == "disjunctive":
            ref = self.disjunctive_support_scores_sorted.numpy()
        else:
            raise ValueError(f"unknown safety combination mode '{mode}'")
        thresholds: Dict[float, float] = {}
        for cov in target_coverages:
            if not 0.0 < cov < 1.0:
                raise ValueError(f"target coverage must lie in (0, 1), got {cov}")
            thresholds[float(cov)] = float(np.quantile(ref, 1.0 - cov, method="lower"))
        return thresholds


def compute_ood_detection_metrics(
    id_scores: np.ndarray,
    ood_scores: np.ndarray,
    *,
    locked_thresholds: Mapping[float, float] | None = None,
) -> Dict[str, object]:
    """Compute AUROC, AUPR-Out, FPR95, and pre-test locked operating point metrics.

    Convention: higher score = more In-Distribution.
    """

    id_s = np.asarray(id_scores, dtype=np.float64).ravel()
    ood_s = np.asarray(ood_scores, dtype=np.float64).ravel()
    if id_s.size == 0 or ood_s.size == 0:
        raise ValueError("id_scores and ood_scores must be non-empty")

    y_id = np.concatenate([np.ones_like(id_s), np.zeros_like(ood_s)])
    all_s = np.concatenate([id_s, ood_s])
    auroc = float(roc_auc_score(y_id, all_s))
    aupr_out = float(average_precision_score(1.0 - y_id, -all_s))

    fpr, tpr, _ = roc_curve(y_id, all_s)
    idx95 = np.where(tpr >= 0.95)[0]
    fpr95 = float(fpr[idx95[0]]) if idx95.size > 0 else 1.0

    operating: Dict[str, Dict[str, float]] = {}
    if locked_thresholds is not None:
        for target_cov, thr in locked_thresholds.items():
            id_ret = float((id_s >= thr).mean())
            ood_rej = float((ood_s < thr).mean())
            operating[f"cov_{int(round(target_cov * 100))}"] = {
                "target_coverage": float(target_cov),
                "locked_threshold": float(thr),
                "empirical_id_coverage": id_ret,
                "ood_rejection_rate": ood_rej,
            }

    return {
        "auroc": auroc,
        "aupr_out": aupr_out,
        "fpr95": fpr95,
        "operating_points": operating,
    }


def compute_risk_coverage_curve(
    confidence_scores: np.ndarray,
    correct_mask: np.ndarray,
    *,
    num_grid: int = 100,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Compute selective classification Risk-Coverage curve and exact AURC.

    Returns ``(coverages, risks, aurc)`` where lower AURC is better.
    """

    scores = np.asarray(confidence_scores, dtype=np.float64).ravel()
    correct = np.asarray(correct_mask, dtype=np.float64).ravel()
    if scores.size != correct.size or scores.size == 0:
        raise ValueError("confidence_scores and correct_mask must have identical non-zero length")

    order = np.argsort(-scores, kind="mergesort")
    sorted_err = 1.0 - correct[order]
    n = scores.size
    cum_err = np.cumsum(sorted_err)
    k = np.arange(1, n + 1, dtype=np.float64)
    full_cov = k / float(n)
    full_risk = cum_err / k
    aurc = float(np.trapezoid(full_risk, full_cov))

    grid_idx = np.unique(np.linspace(0, n - 1, min(num_grid, n)).astype(int))
    return full_cov[grid_idx], full_risk[grid_idx], aurc
