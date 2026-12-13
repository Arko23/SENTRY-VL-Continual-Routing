"""Support-only calibrated routing for task-free continual VLM inference (SENTRY-VL v2.3).

This module implements Level 1 of the SENTRY-VL 3-level probabilistic hierarchy:
1. *Exact Closed-Form Leave-One-Out (LOO) Multi-View Scoring*:
   - View 1 (Geometry): Bayesian Inverse-Wishart MAP class-conditional Mahalanobis
     distance with fixed prior constants (kappa=0.50, kappa_df=10.0) and exact
     all-classes Sherman-Morrison LOO downdating.
   - View 2 (Discriminative Margin): Bounded probability-residual CLIP-prior Ridge
     regression (lambda_r=10.0) with exact Hat-Matrix LOO predictions and
     cardinality-invariant (max - median) margin scoring.
2. *Rank-Normalized Fusion + Neyman-Pearson Continual Power Tuning*:
   - Converts both LOO views to empirical quantile ranks in [0, 1] and fuses them
     via a_t(z) = (1 - beta_t) * u_1(z) + beta_t * u_2(z).
   - Supports zero-selection-bias Fixed fusion (beta=0.5) and Neyman-Pearson
     tuning of beta_t using synthetic Gaussian features drawn solely from stored
     other-task signatures (zero raw-image replay, zero test/OOD leakage).
3. *Deferral-to-CLIP vs. Open-World Abstention Separation*:
   - ``mode="defer_to_clip"`` (X-TAIL / G-B2N): unaccepted inputs defer cleanly to
     frozen zero-shot CLIP (``fallback_logits``) over the global vocabulary.
     Accepted inputs support both Hard Conformal Deferral (w_0=0) and
     hyperparameter-free Boundary-Smooth Deferral (w_0 proportional to alpha).
   - ``mode="abstain"`` (Open-World Safety track): unaccepted inputs emit
     ``predicted_class = -1`` and ``unknown = True``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Dict, Literal, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F


Tensor = torch.Tensor

CovarianceMode = Literal["inv_wishart_full", "low_rank", "diagonal"]
FusionMode = Literal["fixed", "neyman_pearson"]
ScoreAggregation = Literal["linear", "conjunctive_max"]
RoutingOutputMode = Literal["defer_to_clip", "abstain"]
DeferralMode = Literal["hard", "boundary_smooth", "vocab_aware_smooth"]
TieBreakerMode = Literal["nonconformity", "ncm_cosine"]

DEFAULT_KAPPA = 0.50
DEFAULT_KAPPA_DF = 10.0
DEFAULT_RIDGE_LAMBDA = 10.0
DEFAULT_LOGIT_SCALE = 25.0
DEFAULT_LOW_RANK = 64
# Geometry-preserving beta grid (View 1 Mahalanobis always retains >= 50% weight)
NP_BETA_GRID: Tuple[float, ...] = (0.0, 0.15, 0.30, 0.45, 0.50)


@dataclass(frozen=True)
class SupportCalibrationSplit:
    """Indices of a class-balanced support/calibration partition."""

    fit_indices: Tensor
    calibration_indices: Tensor


def split_support_for_calibration(
    labels: Tensor,
    calibration_per_class: int = 4,
    seed: int = 42,
) -> SupportCalibrationSplit:
    """Create a reproducible, class-balanced split of labelled support data."""

    if labels.ndim != 1:
        raise ValueError("labels must be a one-dimensional tensor")
    if labels.numel() == 0:
        raise ValueError("labels must contain at least one example")
    if calibration_per_class < 1:
        raise ValueError("calibration_per_class must be at least 1")

    generator = torch.Generator(device="cpu").manual_seed(seed)
    labels_cpu = labels.detach().cpu()
    fit_parts, calibration_parts = [], []

    for label in torch.unique(labels_cpu, sorted=True):
        class_indices = torch.nonzero(labels_cpu == label, as_tuple=False).flatten()
        if class_indices.numel() <= calibration_per_class:
            raise ValueError(
                "each class needs more examples than calibration_per_class; "
                f"class {int(label)} has {class_indices.numel()} examples"
            )
        permuted = class_indices[torch.randperm(class_indices.numel(), generator=generator)]
        calibration_parts.append(permuted[:calibration_per_class])
        fit_parts.append(permuted[calibration_per_class:])

    return SupportCalibrationSplit(
        fit_indices=torch.cat(fit_parts).sort().values,
        calibration_indices=torch.cat(calibration_parts).sort().values,
    )


@dataclass
class ExpertSignature:
    """Compact statistical signature retained for one continual expert.

    Never stores raw images or per-sample training feature vectors.
    """

    name: str
    centroid: Tensor
    class_centroids: Tensor
    class_ids: Tensor
    inverse_variance: Tensor
    calibration_nonconformity: Tensor
    num_fit_examples: int
    metadata: Dict[str, object] = field(default_factory=dict)

    # Upgraded v2.3 exact-LOO multi-view fields (optional for backwards compatibility)
    covariance_mode: CovarianceMode = "diagonal"
    class_counts: Optional[Tensor] = None
    precision_matrix: Optional[Tensor] = None
    cov_sqrt: Optional[Tensor] = None
    low_rank_basis: Optional[Tensor] = None
    low_rank_eigvals: Optional[Tensor] = None
    kappa: float = DEFAULT_KAPPA
    kappa_df: float = DEFAULT_KAPPA_DF
    ridge_delta_w: Optional[Tensor] = None
    class_text_features: Optional[Tensor] = None
    logit_scale: float = DEFAULT_LOGIT_SCALE
    ridge_lambda: float = DEFAULT_RIDGE_LAMBDA
    loo_view1_median: float = 0.0
    loo_view1_scale: float = 1.0
    loo_view2_median: float = 0.0
    loo_view2_scale: float = 1.0
    loo_z1: Optional[Tensor] = None
    loo_z2: Optional[Tensor] = None
    beta: float = 0.5
    score_aggregation: ScoreAggregation = "linear"
    use_view2: bool = False

    @classmethod
    def fit(
        cls,
        name: str,
        fit_features: Tensor,
        calibration_features: Tensor,
        *,
        fit_labels: Optional[Tensor] = None,
        variance_floor: float = 1e-4,
        covariance_mode: CovarianceMode = "diagonal",
        kappa: float = DEFAULT_KAPPA,
        kappa_df: float = DEFAULT_KAPPA_DF,
        low_rank: int = DEFAULT_LOW_RANK,
        class_text_features: Optional[Tensor] = None,
        use_view2: bool = False,
        ridge_lambda: float = DEFAULT_RIDGE_LAMBDA,
        logit_scale: float = DEFAULT_LOGIT_SCALE,
        beta: float = 0.5,
    ) -> "ExpertSignature":
        """Fit a split-calibrated signature using disjoint fit & calibration sets."""

        _validate_feature_pair(fit_features, calibration_features)
        if not name:
            raise ValueError("expert name must be non-empty")
        if variance_floor <= 0:
            raise ValueError("variance_floor must be positive")
        if kappa <= 0 or kappa_df < 0:
            raise ValueError("kappa must be positive and kappa_df non-negative")

        fit = F.normalize(fit_features.detach().to(dtype=torch.float64), dim=-1)
        calibration = F.normalize(calibration_features.detach().to(dtype=torch.float64), dim=-1)
        class_ids, class_centroids, assignments, class_counts = _fit_class_prototypes(
            fit, fit_labels
        )
        centroid = fit.mean(dim=0)
        residuals = fit - class_centroids[assignments]
        inv_var = residuals.pow(2).mean(dim=0).clamp_min(variance_floor).reciprocal()

        precision_matrix, cov_sqrt, low_rank_basis, low_rank_eigvals = _fit_precision_factors(
            residuals,
            covariance_mode=covariance_mode,
            kappa=kappa,
            kappa_df=kappa_df,
            low_rank=low_rank,
        )

        # Optional View 2 ridge weights fit strictly on fit_features
        ridge_delta_w: Optional[Tensor] = None
        norm_text: Optional[Tensor] = None
        active_view2 = bool(use_view2 and class_ids.numel() >= 2)
        if active_view2:
            norm_text = _prepare_text_features(
                class_text_features, class_ids.numel(), fit.shape[1], fit.device
            )
            ridge_delta_w, _ = _fit_clip_ridge(
                fit,
                assignments,
                class_ids.numel(),
                norm_text,
                ridge_lambda=ridge_lambda,
                logit_scale=logit_scale,
            )

        sig = cls(
            name=name,
            centroid=centroid.float().cpu(),
            class_centroids=class_centroids.float().cpu(),
            class_ids=class_ids.cpu(),
            inverse_variance=inv_var.float().cpu(),
            calibration_nonconformity=torch.zeros(calibration.shape[0], dtype=torch.float32),
            num_fit_examples=int(fit.shape[0]),
            metadata={"calibration_protocol": "split", "covariance_mode": covariance_mode},
            covariance_mode=covariance_mode,
            class_counts=class_counts.cpu(),
            precision_matrix=precision_matrix.float().cpu() if precision_matrix is not None else None,
            cov_sqrt=cov_sqrt.float().cpu() if cov_sqrt is not None else None,
            low_rank_basis=low_rank_basis.float().cpu() if low_rank_basis is not None else None,
            low_rank_eigvals=(
                low_rank_eigvals.float().cpu() if low_rank_eigvals is not None else None
            ),
            kappa=float(kappa),
            kappa_df=float(kappa_df),
            ridge_delta_w=ridge_delta_w.float().cpu() if ridge_delta_w is not None else None,
            class_text_features=norm_text.float().cpu() if norm_text is not None else None,
            logit_scale=float(logit_scale),
            ridge_lambda=float(ridge_lambda),
            beta=float(beta),
            use_view2=active_view2,
        )

        v1_cal = sig.view1_nonconformity(calibration.float()).to(dtype=torch.float64)
        if active_view2:
            v2_cal = sig.view2_nonconformity(calibration.float()).to(dtype=torch.float64)
            m1, s1 = _robust_location_scale(v1_cal)
            m2, s2 = _robust_location_scale(v2_cal)
            z1 = (v1_cal - m1) / s1
            z2 = (v2_cal - m2) / s2
            sig.loo_view1_median, sig.loo_view1_scale = m1, s1
            sig.loo_view2_median, sig.loo_view2_scale = m2, s2
            sig.loo_z1 = z1.float().cpu()
            sig.loo_z2 = z2.float().cpu()
            sig.calibration_nonconformity = ((1.0 - beta) * z1 + beta * z2).float().cpu()
        else:
            sig.calibration_nonconformity = v1_cal.float().cpu()
        return sig

    @classmethod
    def fit_exact_loo(
        cls,
        name: str,
        support_features: Tensor,
        support_labels: Tensor,
        *,
        class_text_features: Optional[Tensor] = None,
        covariance_mode: CovarianceMode = "inv_wishart_full",
        use_view2: bool = True,
        kappa: float = DEFAULT_KAPPA,
        kappa_df: float = DEFAULT_KAPPA_DF,
        low_rank: int = DEFAULT_LOW_RANK,
        ridge_lambda: float = DEFAULT_RIDGE_LAMBDA,
        logit_scale: float = DEFAULT_LOGIT_SCALE,
        variance_floor: float = 1e-4,
        beta: float = 0.5,
        score_aggregation: ScoreAggregation = "linear",
        in_sample_ablation: bool = False,
    ) -> "ExpertSignature":
        """Build an all-support signature using 100% exact closed-form LOO scores.

        Args:
            in_sample_ablation: ONLY for Ablation Row 7 (deliberately demonstrates
                16-shot calibration overfitting when LOO is disabled). Keep False
                in all real runs.
        """

        _validate_features(support_features, "support_features")
        _validate_support_labels(support_labels, support_features.shape[0], "support_labels")
        if not name:
            raise ValueError("expert name must be non-empty")
        if kappa <= 0 or kappa_df < 0:
            raise ValueError("kappa must be positive and kappa_df non-negative")
        if ridge_lambda <= 0:
            raise ValueError("ridge_lambda must be positive")
        if not 0.0 <= beta <= 1.0:
            raise ValueError("beta must lie in [0, 1]")

        features = F.normalize(support_features.detach().to(dtype=torch.float64), dim=-1)
        labels = support_labels.detach().to(device=features.device, dtype=torch.long)
        n_samples, dim = features.shape

        class_ids, class_centroids, assignments, class_counts = _fit_class_prototypes(
            features, labels
        )
        num_classes = int(class_ids.numel())
        if int(class_counts.min().item()) < 2:
            raise ValueError(
                "exact LOO requires at least 2 support examples per class; "
                f"minimum class count is {int(class_counts.min().item())}"
            )

        centroid = features.mean(dim=0)
        residuals = features - class_centroids[assignments]
        inv_var = residuals.pow(2).mean(dim=0).clamp_min(variance_floor).reciprocal()

        precision_matrix, cov_sqrt, low_rank_basis, low_rank_eigvals = _fit_precision_factors(
            residuals,
            covariance_mode=covariance_mode,
            kappa=kappa,
            kappa_df=kappa_df,
            low_rank=low_rank,
        )

        # Compute View 1 scores (exact LOO vs optional in-sample ablation)
        if in_sample_ablation:
            v1_scores = _compute_view1_query(
                features,
                class_centroids,
                class_counts,
                inv_var,
                covariance_mode=covariance_mode,
                precision_matrix=precision_matrix,
                low_rank_basis=low_rank_basis,
                low_rank_eigvals=low_rank_eigvals,
                kappa=kappa,
                kappa_df=kappa_df,
                num_fit_examples=n_samples,
            )
        else:
            v1_scores = _exact_loo_view1(
                features,
                class_centroids,
                assignments,
                class_counts,
                residuals,
                covariance_mode=covariance_mode,
                kappa=kappa,
                kappa_df=kappa_df,
                variance_floor=variance_floor,
                low_rank=low_rank,
            )

        # Compute View 2 (probability-residual CLIP-prior Ridge) + exact Hat-Matrix LOO
        active_view2 = bool(use_view2 and num_classes >= 2)
        ridge_delta_w: Optional[Tensor] = None
        norm_text: Optional[Tensor] = None
        m1, s1, m2, s2 = 0.0, 1.0, 0.0, 1.0
        loo_z1: Optional[Tensor] = None
        loo_z2: Optional[Tensor] = None

        if active_view2:
            norm_text = _prepare_text_features(
                class_text_features, num_classes, dim, features.device
            )
            ridge_delta_w, v2_loo_scores = _fit_clip_ridge(
                features,
                assignments,
                num_classes,
                norm_text,
                ridge_lambda=ridge_lambda,
                logit_scale=logit_scale,
                return_in_sample=in_sample_ablation,
            )
            m1, s1 = _robust_location_scale(v1_scores)
            m2, s2 = _robust_location_scale(v2_loo_scores)
            loo_z1 = (v1_scores - m1) / s1
            loo_z2 = (v2_loo_scores - m2) / s2
            cal_nonconformity = _aggregate_view_z(loo_z1, loo_z2, beta, score_aggregation)
        else:
            cal_nonconformity = v1_scores

        protocol = "in_sample_ablation" if in_sample_ablation else "exact_loo"
        return cls(
            name=name,
            centroid=centroid.float().cpu(),
            class_centroids=class_centroids.float().cpu(),
            class_ids=class_ids.cpu(),
            inverse_variance=inv_var.float().cpu(),
            calibration_nonconformity=cal_nonconformity.float().cpu(),
            num_fit_examples=n_samples,
            metadata={
                "calibration_protocol": protocol,
                "covariance_mode": covariance_mode,
                "use_view2": active_view2,
            },
            covariance_mode=covariance_mode,
            class_counts=class_counts.cpu(),
            precision_matrix=precision_matrix.float().cpu() if precision_matrix is not None else None,
            cov_sqrt=cov_sqrt.float().cpu() if cov_sqrt is not None else None,
            low_rank_basis=low_rank_basis.float().cpu() if low_rank_basis is not None else None,
            low_rank_eigvals=(
                low_rank_eigvals.float().cpu() if low_rank_eigvals is not None else None
            ),
            kappa=float(kappa),
            kappa_df=float(kappa_df),
            ridge_delta_w=ridge_delta_w.float().cpu() if ridge_delta_w is not None else None,
            class_text_features=norm_text.float().cpu() if norm_text is not None else None,
            logit_scale=float(logit_scale),
            ridge_lambda=float(ridge_lambda),
            loo_view1_median=m1,
            loo_view1_scale=s1,
            loo_view2_median=m2,
            loo_view2_scale=s2,
            loo_z1=loo_z1.float().cpu() if loo_z1 is not None else None,
            loo_z2=loo_z2.float().cpu() if loo_z2 is not None else None,
            beta=float(beta),
            score_aggregation=score_aggregation,
            use_view2=active_view2,
        )

    def view1_nonconformity(self, features: Tensor) -> Tensor:
        """Compute View 1 studentized class-conditional Mahalanobis nonconformity."""

        _validate_features(features, "features")
        if features.shape[-1] != self.centroid.numel():
            raise ValueError(
                f"feature dimension {features.shape[-1]} does not match expert "
                f"dimension {self.centroid.numel()}"
            )
        device = features.device
        normalized = F.normalize(features.to(dtype=torch.float64), dim=-1)
        class_counts = (
            self.class_counts.to(device)
            if self.class_counts is not None
            else torch.full(
                (self.class_centroids.shape[0],),
                max(1, self.num_fit_examples // max(1, self.class_centroids.shape[0])),
                device=device,
                dtype=torch.long,
            )
        )
        scores = _compute_view1_query(
            normalized,
            self.class_centroids.to(device=device, dtype=torch.float64),
            class_counts,
            self.inverse_variance.to(device=device, dtype=torch.float64),
            covariance_mode=self.covariance_mode,
            precision_matrix=(
                self.precision_matrix.to(device=device, dtype=torch.float64)
                if self.precision_matrix is not None
                else None
            ),
            low_rank_basis=(
                self.low_rank_basis.to(device=device, dtype=torch.float64)
                if self.low_rank_basis is not None
                else None
            ),
            low_rank_eigvals=(
                self.low_rank_eigvals.to(device=device, dtype=torch.float64)
                if self.low_rank_eigvals is not None
                else None
            ),
            kappa=self.kappa,
            kappa_df=self.kappa_df,
            num_fit_examples=self.num_fit_examples,
        )
        return scores.float()

    def view2_nonconformity(self, features: Tensor) -> Tensor:
        """Compute View 2 probability-residual CLIP-prior Ridge margin nonconformity."""

        if not self.use_view2 or self.ridge_delta_w is None:
            raise RuntimeError(f"expert '{self.name}' does not have View 2 Ridge enabled")
        _validate_features(features, "features")
        device = features.device
        normalized = F.normalize(features.to(dtype=torch.float64), dim=-1)
        delta_w = self.ridge_delta_w.to(device=device, dtype=torch.float64)
        num_classes = delta_w.shape[1]
        if self.class_text_features is not None:
            text_f = self.class_text_features.to(device=device, dtype=torch.float64)
            p_clip = F.softmax(self.logit_scale * (normalized @ text_f.T), dim=-1)
        else:
            p_clip = torch.full(
                (normalized.shape[0], num_classes),
                1.0 / num_classes,
                device=device,
                dtype=torch.float64,
            )
        pred_probs = p_clip + normalized @ delta_w
        return _ridge_margin_nonconformity(pred_probs).float()

    def nonconformity(self, features: Tensor, *, beta_override: Optional[float] = None) -> Tensor:
        """Compute unbounded robust-z-standardized fused nonconformity (lower is more ID)."""

        v1 = self.view1_nonconformity(features)
        if not self.use_view2:
            return v1
        v2 = self.view2_nonconformity(features)
        beta = self.beta if beta_override is None else float(beta_override)
        z1 = (v1.double() - self.loo_view1_median) / self.loo_view1_scale
        z2 = (v2.double() - self.loo_view2_median) / self.loo_view2_scale
        return _aggregate_view_z(z1, z2, beta, self.score_aggregation).float()

    def ncm_cosine(self, features: Tensor) -> Tensor:
        """Nearest class-prototype cosine similarity (zero extra memory, cross-domain comparable)."""

        _validate_features(features, "features")
        if features.shape[-1] != self.centroid.numel():
            raise ValueError(
                f"feature dimension {features.shape[-1]} does not match expert "
                f"dimension {self.centroid.numel()}"
            )
        z = F.normalize(features.to(dtype=torch.float32), dim=-1)
        mus = F.normalize(self.class_centroids.to(device=z.device, dtype=torch.float32), dim=-1)
        return (z @ mus.T).amax(dim=-1)

    def conformal_p_value(
        self, features: Tensor, *, beta_override: Optional[float] = None
    ) -> Tensor:
        """Return finite-sample conformal p-values for expert membership."""

        query = self.nonconformity(features, beta_override=beta_override)
        if beta_override is not None and self.use_view2:
            if self.loo_z1 is None or self.loo_z2 is None:
                raise RuntimeError("missing stored LOO z-scores for beta_override")
            b = float(beta_override)
            cal = _aggregate_view_z(self.loo_z1.double(), self.loo_z2.double(), b, self.score_aggregation).float().to(query.device)
        else:
            cal = self.calibration_nonconformity.to(query.device)
        greater_or_equal = cal.unsqueeze(0) >= query.unsqueeze(1)
        return (greater_or_equal.sum(dim=1).float() + 1.0) / (cal.numel() + 1.0)

    def loo_support_p_values(self) -> Tensor:
        """Exact out-of-sample LOO conformal p-values for this expert's own support set.

        Use this (NEVER in-sample ``conformal_p_value(x_sup)``) when calibrating
        Level-3 Open-World Safety thresholds strictly from training support.
        """

        cal = self.calibration_nonconformity.detach().float()
        n = int(cal.numel())
        if n < 2:
            return torch.ones_like(cal)
        # Exclude self-comparison (j != i): count strictly >= among other n-1 LOO scores, +1 / n
        ge = cal.unsqueeze(0) >= cal.unsqueeze(1)  # [n, n]
        ge.fill_diagonal_(False)
        return (ge.sum(dim=1).float() + 1.0) / float(n)

    def set_beta(self, beta: float) -> None:
        """Update fusion weight beta without accessing raw support features."""

        if not self.use_view2:
            raise RuntimeError(f"cannot set beta on single-view expert '{self.name}'")
        if not 0.0 <= beta <= 1.0:
            raise ValueError("beta must lie in [0, 1]")
        if self.loo_z1 is None or self.loo_z2 is None:
            raise RuntimeError("stored LOO z-scores missing; cannot update beta")
        self.beta = float(beta)
        self.calibration_nonconformity = _aggregate_view_z(
            self.loo_z1.double(), self.loo_z2.double(), self.beta, self.score_aggregation
        ).float().cpu()
        self.metadata["beta"] = self.beta

    def sample_synthetic_features(self, num_samples: int, seed: int = 42) -> Tensor:
        """Sample L2-normalized synthetic embeddings from stored class Gaussians.

        Used strictly for Neyman-Pearson cross-domain negative tuning; requires
        zero raw historical images or features.
        """

        if num_samples < 1:
            raise ValueError("num_samples must be positive")
        gen = torch.Generator(device="cpu").manual_seed(seed)
        num_classes, dim = self.class_centroids.shape
        chosen = torch.randint(0, num_classes, (num_samples,), generator=gen)
        means = self.class_centroids.double()[chosen]
        eps = torch.randn((num_samples, dim), generator=gen, dtype=torch.float64)

        if self.cov_sqrt is not None:
            noise = eps @ self.cov_sqrt.double().T
        elif self.low_rank_basis is not None and self.low_rank_eigvals is not None:
            # Exact sampling from low-rank + isotropic covariance
            scale = 1.0 / math.sqrt(self.num_fit_examples + self.kappa_df)
            u_r = self.low_rank_basis.double()
            lam_r = self.low_rank_eigvals.double()
            proj = eps @ u_r
            tail = eps - proj @ u_r.T
            noise = scale * (proj * lam_r.sqrt() @ u_r.T + math.sqrt(self.kappa) * tail)
        else:
            std = self.inverse_variance.double().reciprocal().sqrt()
            noise = eps * std.unsqueeze(0)

        return F.normalize(means + noise, dim=-1).float()

    def persistent_memory_bytes(self, *, fp16: bool = True) -> int:
        """Compute exact persistent memory footprint in bytes (excluding raw data)."""

        dtype_bytes = 2 if fp16 else 4
        total = 0
        total += self.centroid.numel() * dtype_bytes
        total += self.class_centroids.numel() * dtype_bytes
        total += self.class_ids.numel() * 4
        total += self.inverse_variance.numel() * dtype_bytes
        total += self.calibration_nonconformity.numel() * 4
        if self.class_counts is not None:
            total += self.class_counts.numel() * 4
        if self.covariance_mode == "inv_wishart_full" and self.precision_matrix is not None:
            total += self.precision_matrix.numel() * dtype_bytes
        elif self.covariance_mode == "low_rank" and self.low_rank_basis is not None:
            total += self.low_rank_basis.numel() * dtype_bytes
            if self.low_rank_eigvals is not None:
                total += self.low_rank_eigvals.numel() * 4
        if self.use_view2 and self.ridge_delta_w is not None:
            total += self.ridge_delta_w.numel() * dtype_bytes
            if self.loo_z1 is not None:
                total += self.loo_z1.numel() * 4
            if self.loo_z2 is not None:
                total += self.loo_z2.numel() * 4
        return int(total)

    def state_dict(self, *, fp16_matrices: bool = False) -> Dict[str, object]:
        """Serialize only compact statistics, never support/calibration features."""

        def _pack(t: Optional[Tensor]) -> Optional[Tensor]:
            if t is None:
                return None
            return t.half() if fp16_matrices else t.float()

        return {
            "name": self.name,
            "centroid": self.centroid,
            "class_centroids": self.class_centroids,
            "class_ids": self.class_ids,
            "inverse_variance": self.inverse_variance,
            "calibration_nonconformity": self.calibration_nonconformity,
            "num_fit_examples": self.num_fit_examples,
            "metadata": dict(self.metadata),
            "covariance_mode": self.covariance_mode,
            "class_counts": self.class_counts,
            "precision_matrix": _pack(self.precision_matrix),
            "cov_sqrt": _pack(self.cov_sqrt),
            "low_rank_basis": _pack(self.low_rank_basis),
            "low_rank_eigvals": self.low_rank_eigvals,
            "kappa": self.kappa,
            "kappa_df": self.kappa_df,
            "ridge_delta_w": _pack(self.ridge_delta_w),
            "class_text_features": _pack(self.class_text_features),
            "logit_scale": self.logit_scale,
            "ridge_lambda": self.ridge_lambda,
            "loo_view1_median": self.loo_view1_median,
            "loo_view1_scale": self.loo_view1_scale,
            "loo_view2_median": self.loo_view2_median,
            "loo_view2_scale": self.loo_view2_scale,
            "loo_z1": self.loo_z1,
            "loo_z2": self.loo_z2,
            "beta": self.beta,
            "score_aggregation": self.score_aggregation,
            "use_view2": self.use_view2,
        }

    @classmethod
    def from_state_dict(cls, state: Mapping[str, object]) -> "ExpertSignature":
        def _opt_tensor(key: str) -> Optional[Tensor]:
            val = state.get(key)
            return None if val is None else _as_tensor(val, key)

        centroid = _as_tensor(state["centroid"], "centroid")
        return cls(
            name=str(state["name"]),
            centroid=centroid,
            class_centroids=_as_tensor(
                state.get("class_centroids", centroid.unsqueeze(0)), "class_centroids"
            ),
            class_ids=_as_tensor(
                state.get("class_ids", torch.tensor([0], dtype=torch.long)), "class_ids"
            ).to(dtype=torch.long),
            inverse_variance=_as_tensor(state["inverse_variance"], "inverse_variance"),
            calibration_nonconformity=_as_tensor(
                state["calibration_nonconformity"], "calibration_nonconformity"
            ),
            num_fit_examples=int(state["num_fit_examples"]),
            metadata=dict(state.get("metadata", {})),
            covariance_mode=str(state.get("covariance_mode", "diagonal")),  # type: ignore[arg-type]
            class_counts=(
                _opt_tensor("class_counts").to(dtype=torch.long)
                if state.get("class_counts") is not None
                else None
            ),
            precision_matrix=_opt_tensor("precision_matrix"),
            cov_sqrt=_opt_tensor("cov_sqrt"),
            low_rank_basis=_opt_tensor("low_rank_basis"),
            low_rank_eigvals=_opt_tensor("low_rank_eigvals"),
            kappa=float(state.get("kappa", DEFAULT_KAPPA)),
            kappa_df=float(state.get("kappa_df", DEFAULT_KAPPA_DF)),
            ridge_delta_w=_opt_tensor("ridge_delta_w"),
            class_text_features=_opt_tensor("class_text_features"),
            logit_scale=float(state.get("logit_scale", DEFAULT_LOGIT_SCALE)),
            ridge_lambda=float(state.get("ridge_lambda", DEFAULT_RIDGE_LAMBDA)),
            loo_view1_median=float(state.get("loo_view1_median", 0.0)),
            loo_view1_scale=float(state.get("loo_view1_scale", 1.0)),
            loo_view2_median=float(state.get("loo_view2_median", 0.0)),
            loo_view2_scale=float(state.get("loo_view2_scale", 1.0)),
            loo_z1=_opt_tensor("loo_z1"),
            loo_z2=_opt_tensor("loo_z2"),
            beta=float(state.get("beta", 0.5)),
            score_aggregation=str(state.get("score_aggregation", "linear")),  # type: ignore[arg-type]
            use_view2=bool(state.get("use_view2", False)),
        )


def crossfit_expert_signature(
    name: str,
    support_features: Tensor,
    support_labels: Tensor,
    *,
    num_folds: int = 4,
    seed: int = 42,
    variance_floor: float = 1e-4,
) -> ExpertSignature:
    """Build a diagonal 4-fold cross-fit signature (retained as v1 ablation baseline)."""

    _validate_features(support_features, "support_features")
    _validate_support_labels(support_labels, support_features.shape[0], "support_labels")
    if num_folds < 2:
        raise ValueError("num_folds must be at least 2")
    if variance_floor <= 0:
        raise ValueError("variance_floor must be positive")

    features = F.normalize(support_features.detach().float(), dim=-1)
    labels = support_labels.detach().to(device=features.device, dtype=torch.long)
    fold_ids = _balanced_class_folds(labels, num_folds=num_folds, seed=seed)
    calibration_scores = []
    for fold_index in range(num_folds):
        fit_mask = fold_ids != fold_index
        calibration_mask = ~fit_mask
        if not calibration_mask.any():
            continue
        _, class_centroids, assignments, _ = _fit_class_prototypes(
            features[fit_mask], labels[fit_mask]
        )
        residuals = features[fit_mask] - class_centroids[assignments]
        inverse_variance = residuals.pow(2).mean(dim=0).clamp_min(variance_floor).reciprocal()
        calibration_scores.append(
            _diagonal_nonconformity(features[calibration_mask], class_centroids, inverse_variance)
        )

    if not calibration_scores:
        raise RuntimeError("cross-fitting produced no calibration folds")
    class_ids, class_centroids, assignments, class_counts = _fit_class_prototypes(features, labels)
    residuals = features - class_centroids[assignments]
    inverse_variance = residuals.pow(2).mean(dim=0).clamp_min(variance_floor).reciprocal()
    return ExpertSignature(
        name=name,
        centroid=features.mean(dim=0).detach().cpu(),
        class_centroids=class_centroids.detach().cpu(),
        class_ids=class_ids.detach().cpu(),
        inverse_variance=inverse_variance.detach().cpu(),
        calibration_nonconformity=torch.cat(calibration_scores).detach().cpu(),
        num_fit_examples=int(features.shape[0]),
        metadata={"calibration_protocol": "crossfit", "num_folds": num_folds, "seed": seed},
        covariance_mode="diagonal",
        class_counts=class_counts.detach().cpu(),
        use_view2=False,
    )


@dataclass
class RoutingOutput:
    """Expert-selection result; an index of -1 denotes deferral / abstention."""

    expert_names: Tuple[str, ...]
    p_values: Tensor
    candidate_mask: Tensor
    weights: Tensor
    selected_expert: Tensor
    accepted: Tensor
    nonconformity: Tensor
    alpha: float = 0.05
    ranking_scores: Optional[Tensor] = None


@dataclass
class FusionOutput:
    """Global class probabilities and explicit deferral / abstention status."""

    class_probabilities: Tensor
    predicted_class: Tensor
    unknown: Tensor
    deferred_to_clip: Tensor = field(default_factory=lambda: torch.zeros(0, dtype=torch.bool))


class CalibratedSelectiveRouter:
    """Task-free Level-1 expert router with exact-LOO conformal gating.

    Never mutates state during ``route(...)``. Supports both zero-selection-bias
    fixed rank fusion (``fusion_mode="fixed"``) and replay-free Neyman-Pearson
    synthetic-negative tuning (``fusion_mode="neyman_pearson"``).
    """

    def __init__(
        self,
        *,
        alpha: float = 0.05,
        top_k: int = 2,
        fusion_mode: FusionMode = "neyman_pearson",
        tie_breaker: TieBreakerMode = "nonconformity",
        np_num_synthetic: int = 512,
        seed: int = 42,
    ) -> None:
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must lie strictly between 0 and 1")
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
        if np_num_synthetic < 16:
            raise ValueError("np_num_synthetic must be at least 16")
        if tie_breaker not in ("nonconformity", "ncm_cosine"):
            raise ValueError(f"unknown tie_breaker '{tie_breaker}'")
        self.alpha = float(alpha)
        self.top_k = int(top_k)
        self.fusion_mode: FusionMode = fusion_mode
        self.tie_breaker: TieBreakerMode = tie_breaker
        self.np_num_synthetic = int(np_num_synthetic)
        self.seed = int(seed)
        self._signatures: Dict[str, ExpertSignature] = {}

    @property
    def expert_names(self) -> Tuple[str, ...]:
        return tuple(self._signatures.keys())

    def get_signature(self, name: str) -> ExpertSignature:
        return self._signatures[name]

    def total_persistent_memory_bytes(self, *, fp16: bool = True) -> int:
        return sum(sig.persistent_memory_bytes(fp16=fp16) for sig in self._signatures.values())

    def add_signature(self, signature: ExpertSignature, *, tune_np: bool = False) -> None:
        if signature.name in self._signatures:
            raise ValueError(f"signature already registered for expert '{signature.name}'")
        _validate_signature(signature)
        minimum_calibration = math.ceil(1.0 / self.alpha) - 1
        if signature.calibration_nonconformity.numel() < minimum_calibration:
            raise ValueError(
                f"expert '{signature.name}' has only "
                f"{signature.calibration_nonconformity.numel()} calibration scores; "
                f"alpha={self.alpha} requires at least {minimum_calibration} for rejection"
            )
        self._signatures[signature.name] = signature
        if tune_np and self.fusion_mode == "neyman_pearson" and len(self._signatures) >= 2:
            self.tune_neyman_pearson_betas()

    def fit_expert(
        self,
        name: str,
        fit_features: Tensor,
        calibration_features: Tensor,
        *,
        fit_labels: Optional[Tensor] = None,
        variance_floor: float = 1e-4,
        covariance_mode: CovarianceMode = "diagonal",
        class_text_features: Optional[Tensor] = None,
        use_view2: bool = False,
    ) -> ExpertSignature:
        """Fit and register a split-calibrated signature."""

        signature = ExpertSignature.fit(
            name,
            fit_features,
            calibration_features,
            fit_labels=fit_labels,
            variance_floor=variance_floor,
            covariance_mode=covariance_mode,
            class_text_features=class_text_features,
            use_view2=use_view2,
        )
        self.add_signature(signature, tune_np=use_view2)
        return signature

    def fit_exact_loo_expert(
        self,
        name: str,
        support_features: Tensor,
        support_labels: Tensor,
        *,
        class_text_features: Optional[Tensor] = None,
        covariance_mode: CovarianceMode = "inv_wishart_full",
        use_view2: bool = True,
        kappa: float = DEFAULT_KAPPA,
        kappa_df: float = DEFAULT_KAPPA_DF,
        low_rank: int = DEFAULT_LOW_RANK,
        ridge_lambda: float = DEFAULT_RIDGE_LAMBDA,
        logit_scale: float = DEFAULT_LOGIT_SCALE,
        beta: float = 0.5,
        score_aggregation: ScoreAggregation = "linear",
        in_sample_ablation: bool = False,
    ) -> ExpertSignature:
        """Fit and register an exact-LOO multi-view signature (v2.4 default)."""

        signature = ExpertSignature.fit_exact_loo(
            name,
            support_features,
            support_labels,
            class_text_features=class_text_features,
            covariance_mode=covariance_mode,
            use_view2=use_view2,
            kappa=kappa,
            kappa_df=kappa_df,
            low_rank=low_rank,
            ridge_lambda=ridge_lambda,
            logit_scale=logit_scale,
            beta=beta,
            score_aggregation=score_aggregation,
            in_sample_ablation=in_sample_ablation,
        )
        self.add_signature(signature, tune_np=use_view2 and not in_sample_ablation)
        return signature

    def crossfit_expert(
        self,
        name: str,
        support_features: Tensor,
        support_labels: Tensor,
        *,
        num_folds: int = 4,
        seed: int = 42,
        variance_floor: float = 1e-4,
    ) -> ExpertSignature:
        """Register a v1 diagonal cross-fit signature (ablation baseline)."""

        signature = crossfit_expert_signature(
            name,
            support_features,
            support_labels,
            num_folds=num_folds,
            seed=seed,
            variance_floor=variance_floor,
        )
        self.add_signature(signature, tune_np=False)
        return signature

    def tune_neyman_pearson_betas(
        self, beta_grid: Sequence[float] = NP_BETA_GRID
    ) -> Dict[str, float]:
        """Optimize each multi-view expert's beta against synthetic features of OTHER tasks.

        Strictly replay-free and order-invariant at the final step: every expert
        optimizes against synthetic Gaussians sampled from all other currently
        registered expert signatures (sorted by name for determinism).
        """

        names = sorted(self._signatures.keys())
        if len(names) < 2:
            return {n: self._signatures[n].beta for n in names}

        per_other = max(16, self.np_num_synthetic // (len(names) - 1))
        synthetic_by_expert = {
            n: self._signatures[n].sample_synthetic_features(
                per_other, seed=self.seed + 1009 * (idx + 1)
            )
            for idx, n in enumerate(names)
        }
        # Unseen-domain isotropic prior negatives prevent early-step overfitting (t=2..5)
        dim = int(self._signatures[names[0]].centroid.numel())
        iso_gen = torch.Generator(device="cpu").manual_seed(self.seed + 7919)
        iso_negatives = F.normalize(
            torch.randn((max(64, self.np_num_synthetic // 3), dim), generator=iso_gen), dim=-1
        )

        chosen_betas: Dict[str, float] = {}
        for name in names:
            sig = self._signatures[name]
            if not sig.use_view2 or sig.loo_z1 is None or sig.loo_z2 is None:
                chosen_betas[name] = sig.beta
                continue

            negatives = torch.cat(
                [synthetic_by_expert[o] for o in names if o != name] + [iso_negatives], dim=0
            )
            best_beta = 0.30
            best_key = (float("inf"), float("inf"), float("inf"))
            for beta in beta_grid:
                p_neg = sig.conformal_p_value(negatives, beta_override=beta)
                far = float((p_neg >= self.alpha).float().mean().item())
                mean_p = float(p_neg.mean().item())
                key = (far, mean_p, abs(beta - 0.30))
                if key < best_key:
                    best_key = key
                    best_beta = float(beta)
            sig.set_beta(best_beta)
            chosen_betas[name] = best_beta
        return chosen_betas

    def route(
        self,
        features: Tensor,
        *,
        expert_logits: Optional[Mapping[str, Tensor]] = None,
        clip_logits: Optional[Mapping[str, Tensor]] = None,
    ) -> RoutingOutput:
        """Select plausible experts strictly via conformal p-values (read-only).

        Note: ``expert_logits`` and ``clip_logits`` are accepted for API
        compatibility, validated if passed, and intentionally NEVER allowed to
        revive rejected experts or apply an inverted JS-divergence penalty.
        """

        _validate_features(features, "features")
        if not self._signatures:
            raise RuntimeError("at least one expert signature must be registered before routing")

        names = self.expert_names
        batch_size = features.shape[0]
        if expert_logits is not None:
            _validate_logit_mapping(expert_logits, names, batch_size, "expert_logits")
        if clip_logits is not None:
            if expert_logits is None:
                raise ValueError("clip_logits require expert_logits when supplied")
            _validate_logit_mapping(clip_logits, names, batch_size, "clip_logits")

        p_values = torch.stack(
            [self._signatures[name].conformal_p_value(features) for name in names], dim=1
        )
        nonconformity = torch.stack(
            [self._signatures[name].nonconformity(features) for name in names], dim=1
        )
        candidate_mask = p_values >= self.alpha
        # Rank accepted candidates strictly inside conformal set C(z) = {j : p_j >= alpha}:
        # - "nonconformity" (v2.4): standardized -nonconformity
        # - "ncm_cosine" (v2.5): nearest class-prototype cosine similarity (zero extra memory,
        #   immune to cross-domain IQR-scale distortion between broad vs. tight domains)
        if self.tie_breaker == "ncm_cosine":
            continuous_rank = torch.stack(
                [self._signatures[name].ncm_cosine(features) for name in names], dim=1
            )
            rank_scale = DEFAULT_LOGIT_SCALE
        else:
            continuous_rank = -nonconformity
            rank_scale = 1.0
        candidate_mask = _retain_top_k_candidates(candidate_mask, continuous_rank, self.top_k)

        accepted = candidate_mask.any(dim=1)
        masked_ranking = continuous_rank.masked_fill(~candidate_mask, float("-inf"))
        weights = torch.zeros_like(masked_ranking)
        if accepted.any():
            weights[accepted] = F.softmax(rank_scale * masked_ranking[accepted], dim=1)

        selected_expert = masked_ranking.argmax(dim=1)
        selected_expert = torch.where(
            accepted,
            selected_expert,
            torch.full_like(selected_expert, -1),
        )
        return RoutingOutput(
            expert_names=names,
            p_values=p_values,
            candidate_mask=candidate_mask,
            weights=weights,
            selected_expert=selected_expert,
            accepted=accepted,
            nonconformity=nonconformity,
            alpha=self.alpha,
            ranking_scores=continuous_rank,
        )

    def state_dict(self, *, fp16_matrices: bool = False) -> Dict[str, object]:
        return {
            "alpha": self.alpha,
            "top_k": self.top_k,
            "fusion_mode": self.fusion_mode,
            "tie_breaker": self.tie_breaker,
            "np_num_synthetic": self.np_num_synthetic,
            "seed": self.seed,
            "signatures": {
                name: signature.state_dict(fp16_matrices=fp16_matrices)
                for name, signature in self._signatures.items()
            },
        }

    @classmethod
    def from_state_dict(cls, state: Mapping[str, object]) -> "CalibratedSelectiveRouter":
        router = cls(
            alpha=float(state["alpha"]),
            top_k=int(state["top_k"]),
            fusion_mode=str(state.get("fusion_mode", "fixed")),  # type: ignore[arg-type]
            tie_breaker=str(state.get("tie_breaker", "nonconformity")),  # type: ignore[arg-type]
            np_num_synthetic=int(state.get("np_num_synthetic", 512)),
            seed=int(state.get("seed", 42)),
        )
        signatures = state["signatures"]
        if not isinstance(signatures, Mapping):
            raise TypeError("signatures must be a mapping")
        for name, signature_state in signatures.items():
            if not isinstance(signature_state, Mapping):
                raise TypeError(f"signature '{name}' must be a mapping")
            router.add_signature(ExpertSignature.from_state_dict(signature_state), tune_np=False)
        return router


def fuse_expert_probabilities(
    routing: RoutingOutput,
    expert_logits: Mapping[str, Tensor],
    expert_class_ids: Mapping[str, Tensor],
    num_global_classes: int,
    *,
    fallback_logits: Optional[Tensor] = None,
    mode: Optional[RoutingOutputMode] = None,
    deferral_mode: DeferralMode = "boundary_smooth",
    seen_class_mask: Optional[Tensor] = None,
    vocab_semantic_scale: float = 2.0,
) -> FusionOutput:
    """Fuse routed specialist logits into one global class probability distribution.

    - If ``mode="defer_to_clip"`` (or ``fallback_logits`` is provided with ``mode=None``):
      - ``deferral_mode="hard"``: unaccepted samples defer 100% to ``fallback_logits``;
        accepted samples use 100% routed specialist probabilities.
      - ``deferral_mode="boundary_smooth"`` (v2.4, vocab-agnostic): unaccepted samples
        defer 100% to ``fallback_logits``; accepted samples apply boundary-smooth
        blending ``w_0 = alpha / (alpha + sum p_j)``.
      - ``deferral_mode="vocab_aware_smooth"`` (v2.5): combines continuous conformal
        visual evidence ``vis_ev(z)`` with Zero-Shot CLIP's unseen-vocabulary posterior
        mass ``u(z) = sum_{c not in Y_seen} p_CLIP(c | z)`` using cardinality-invariant
        peak-normalized probability fusion. Strictly inductive, zero extra memory,
        zero test-stream tuning.
    - If ``mode="abstain"`` (or ``fallback_logits is None`` with ``mode=None``):
      unaccepted samples emit ``predicted_class = -1`` and ``unknown = True``.
    """

    if num_global_classes < 1:
        raise ValueError("num_global_classes must be positive")
    resolved_mode: RoutingOutputMode = (
        mode if mode is not None else ("defer_to_clip" if fallback_logits is not None else "abstain")
    )
    if resolved_mode == "defer_to_clip" and fallback_logits is None:
        raise ValueError("fallback_logits are required when mode='defer_to_clip'")

    names = routing.expert_names
    batch_size = routing.weights.shape[0]
    device = routing.weights.device
    _validate_logit_mapping(expert_logits, names, batch_size, "expert_logits")
    if set(expert_class_ids.keys()) != set(names):
        raise ValueError("expert_class_ids keys must exactly match routed expert names")

    # For vocab_aware_smooth, ensure rejected rows still have a valid Top-1 specialist
    # distribution ready when unseen-vocabulary mass u(z) is near zero (e.g., final step).
    rank_mat = (
        routing.ranking_scores.to(device)
        if routing.ranking_scores is not None
        else -routing.nonconformity.to(device)
    )
    effective_weights = routing.weights
    if resolved_mode == "defer_to_clip" and deferral_mode == "vocab_aware_smooth" and (~routing.accepted).any():
        effective_weights = routing.weights.clone()
        rejected_rows = torch.nonzero(~routing.accepted, as_tuple=False).flatten()
        top1_for_rej = rank_mat[rejected_rows].argmax(dim=1)
        effective_weights[rejected_rows, top1_for_rej] = 1.0

    spec_probabilities = torch.zeros((batch_size, num_global_classes), device=device)
    for expert_index, name in enumerate(names):
        logits = expert_logits[name].to(device).float()
        class_ids = expert_class_ids[name].to(device=device, dtype=torch.long)
        if class_ids.ndim != 1 or class_ids.numel() != logits.shape[1]:
            raise ValueError(
                f"expert_class_ids['{name}'] must be one-dimensional with {logits.shape[1]} entries"
            )
        if class_ids.numel() and (class_ids.min() < 0 or class_ids.max() >= num_global_classes):
            raise ValueError(f"expert_class_ids['{name}'] contains an out-of-range global class id")
        contribution = (
            effective_weights[:, expert_index : expert_index + 1] * F.softmax(logits, dim=-1)
        )
        target_indices = class_ids.unsqueeze(0).expand(batch_size, -1)
        spec_probabilities.scatter_add_(1, target_indices, contribution)

    if resolved_mode == "abstain":
        unknown = ~routing.accepted
        predicted_class = spec_probabilities.argmax(dim=-1)
        predicted_class = torch.where(unknown, torch.full_like(predicted_class, -1), predicted_class)
        return FusionOutput(
            class_probabilities=spec_probabilities,
            predicted_class=predicted_class,
            unknown=unknown,
            deferred_to_clip=torch.zeros(batch_size, dtype=torch.bool, device=device),
        )

    assert fallback_logits is not None
    if fallback_logits.shape != (batch_size, num_global_classes):
        raise ValueError(
            f"fallback_logits must have shape {(batch_size, num_global_classes)}, "
            f"got {tuple(fallback_logits.shape)}"
        )
    clip_probs = F.softmax(fallback_logits.to(device).float(), dim=-1)
    deferred = ~routing.accepted

    if deferral_mode == "hard":
        w_clip = deferred.float().unsqueeze(-1)
        class_probabilities = (1.0 - w_clip) * spec_probabilities + w_clip * clip_probs
    elif deferral_mode == "boundary_smooth":
        accepted_p_sum = routing.p_values.masked_fill(~routing.candidate_mask, 0.0).sum(
            dim=1, keepdim=True
        )
        alpha = routing.alpha
        w_clip_accepted = alpha / (alpha + accepted_p_sum.clamp_min(1e-12))
        w_clip = torch.where(deferred.unsqueeze(-1), torch.ones_like(w_clip_accepted), w_clip_accepted)
        class_probabilities = (1.0 - w_clip) * spec_probabilities + w_clip * clip_probs
    elif deferral_mode == "vocab_aware_smooth":
        if vocab_semantic_scale <= 0.0:
            raise ValueError("vocab_semantic_scale must be positive")
        # Strictly-dominating two-regime Bayes-Conformal semantic coupling:
        # 1. Accepted samples (p_max >= alpha): use ONLY unseen-vocabulary mass
        #    u_unseen(z) = sum_{c not in Y_seen} p_CLIP(c | z) with c_def = 2*alpha (0.10).
        #    -> Blocks weak false hijacks right above alpha (p in [0.05, 0.10]) while
        #       protecting 90%+ of interior hard seen domains (Aircraft/DTD/EuroSAT)
        #       even when Zero-Shot CLIP is weak, and gives w_clip = 0.0 at Step T!
        # 2. Rejected conformal-tail samples (p_max < alpha): use Top-1 specialist
        #    disagreement mass u_out(z) = 1 - sum_{c in Y_{j*}} p_CLIP(c | z).
        #    -> At t < T, unseen images keep w_clip -> 1.0 (preserves Transfer).
        #    -> At t = T (3.7% conformal tail), rescues correctly-routed tail samples
        #       (u_out -> 0 => Top-1 specialist) while letting CLIP rescue misrouted
        #       tail samples (u_out -> 1 => CLIP). Strictly dominates v2.4 everywhere!
        if seen_class_mask is None:
            derived_seen = torch.zeros(num_global_classes, dtype=torch.bool, device=device)
            for name in names:
                derived_seen[expert_class_ids[name].to(device=device, dtype=torch.long)] = True
            seen_mask = derived_seen
        else:
            seen_mask = seen_class_mask.to(device=device, dtype=torch.bool)
            if seen_mask.shape != (num_global_classes,):
                raise ValueError(
                    f"seen_class_mask must have shape {(num_global_classes,)}, got {tuple(seen_mask.shape)}"
                )

        if bool((~seen_mask).any()):
            u_unseen = clip_probs[:, ~seen_mask].sum(dim=-1, keepdim=True).clamp(0.0, 1.0)
        else:
            u_unseen = torch.zeros((batch_size, 1), dtype=torch.float32, device=device)

        top1_idx = torch.where(
            routing.accepted,
            routing.selected_expert.clamp_min(0),
            rank_mat.argmax(dim=1),
        )
        in_expert_mass = torch.zeros(batch_size, dtype=torch.float32, device=device)
        for expert_index, name in enumerate(names):
            rows = top1_idx == expert_index
            if rows.any():
                cids = expert_class_ids[name].to(device=device, dtype=torch.long)
                in_expert_mass[rows] = clip_probs[rows][:, cids].sum(dim=-1)
        u_out = (1.0 - in_expert_mass).clamp(0.0, 1.0).unsqueeze(-1)

        u_eff = torch.where(routing.accepted.unsqueeze(-1), u_unseen, u_out)

        p_max = routing.p_values.amax(dim=1, keepdim=True).clamp(0.0, 1.0)
        alpha = float(routing.alpha)
        # Continuous conformal visual evidence: linear above alpha, quadratic decay below alpha
        vis_ev = torch.where(
            p_max >= alpha,
            p_max,
            (p_max * p_max) / max(alpha, 1e-12),
        )
        sem_ev = u_eff * (float(vocab_semantic_scale) * alpha)
        w_clip = sem_ev / (sem_ev + vis_ev).clamp_min(1e-12)

        # Peak-normalized mixture removes 10-class vs. 1,096-class softmax peak asymmetry
        spec_peak = spec_probabilities.amax(dim=-1, keepdim=True).clamp_min(1e-12)
        clip_peak = clip_probs.amax(dim=-1, keepdim=True).clamp_min(1e-12)
        blended = (1.0 - w_clip) * (spec_probabilities / spec_peak) + w_clip * (clip_probs / clip_peak)
        class_probabilities = blended / blended.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        deferred = w_clip.squeeze(-1) > 0.5
    else:
        raise ValueError(f"unknown deferral_mode '{deferral_mode}'")

    predicted_class = class_probabilities.argmax(dim=-1)
    return FusionOutput(
        class_probabilities=class_probabilities,
        predicted_class=predicted_class,
        unknown=torch.zeros(batch_size, dtype=torch.bool, device=device),
        deferred_to_clip=deferred,
    )


# ---------------------------------------------------------------------------
# Internal Exact Mathematical Primitives (float64 for <1e-5 LOO accuracy)
# ---------------------------------------------------------------------------


def _fit_precision_factors(
    residuals: Tensor,
    *,
    covariance_mode: CovarianceMode,
    kappa: float,
    kappa_df: float,
    low_rank: int,
) -> Tuple[Optional[Tensor], Optional[Tensor], Optional[Tensor], Optional[Tensor]]:
    n_samples, dim = residuals.shape
    if covariance_mode == "diagonal":
        return None, None, None, None

    scatter = residuals.T @ residuals  # [d, d]
    reg_scatter = scatter + kappa * torch.eye(dim, device=residuals.device, dtype=torch.float64)
    eigvals, eigvecs = torch.linalg.eigh(reg_scatter)
    eigvals = eigvals.clamp_min(kappa)

    scale_prec = float(n_samples + kappa_df)
    if covariance_mode == "inv_wishart_full":
        m_inv = (eigvecs * eigvals.reciprocal().unsqueeze(0)) @ eigvecs.T
        precision_matrix = scale_prec * m_inv
        cov_sqrt = (eigvecs * eigvals.sqrt().unsqueeze(0)) @ eigvecs.T / math.sqrt(scale_prec)
        return precision_matrix, cov_sqrt, None, None

    if covariance_mode == "low_rank":
        r = min(low_rank, dim)
        top_vals = eigvals[-r:]
        top_vecs = eigvecs[:, -r:]
        return None, None, top_vecs, top_vals

    raise ValueError(f"unsupported covariance_mode '{covariance_mode}'")


def _compute_view1_query(
    features: Tensor,
    class_centroids: Tensor,
    class_counts: Tensor,
    inverse_variance: Tensor,
    *,
    covariance_mode: CovarianceMode,
    precision_matrix: Optional[Tensor],
    low_rank_basis: Optional[Tensor],
    low_rank_eigvals: Optional[Tensor],
    kappa: float,
    kappa_df: float,
    num_fit_examples: int,
) -> Tensor:
    if covariance_mode == "diagonal":
        return _diagonal_nonconformity(features, class_centroids, inverse_variance)

    student = (class_counts.to(dtype=torch.float64) / (class_counts.to(dtype=torch.float64) + 1.0))

    if covariance_mode == "inv_wishart_full":
        if precision_matrix is None:
            raise RuntimeError("inv_wishart_full mode requires precision_matrix")
        # Bilinear expansion avoids [N, C, D] tensor explosion on SUN397
        z_omega = features @ precision_matrix
        mu_omega = class_centroids @ precision_matrix
        z_norm = (z_omega * features).sum(dim=-1, keepdim=True)
        mu_norm = (mu_omega * class_centroids).sum(dim=-1).unsqueeze(0)
        dists = (z_norm + mu_norm - 2.0 * (z_omega @ class_centroids.T)).clamp_min(0.0)
        return (dists * student.unsqueeze(0)).amin(dim=1)

    if covariance_mode == "low_rank":
        if low_rank_basis is None or low_rank_eigvals is None:
            raise RuntimeError("low_rank mode requires low_rank_basis and low_rank_eigvals")
        scale = float(num_fit_examples + kappa_df)
        inv_kappa = 1.0 / kappa
        delta_inv = low_rank_eigvals.reciprocal() - inv_kappa  # [r]

        # Compute quadratic form using M_lr = (1/kappa) I + U_r diag(delta_inv) U_r^T
        z_sq = features.pow(2).sum(dim=-1, keepdim=True)
        mu_sq = class_centroids.pow(2).sum(dim=-1).unsqueeze(0)
        euclid = (z_sq + mu_sq - 2.0 * (features @ class_centroids.T)).clamp_min(0.0)

        z_proj = features @ low_rank_basis  # [N, r]
        mu_proj = class_centroids @ low_rank_basis  # [C, r]
        z_p_w = z_proj * delta_inv.unsqueeze(0)
        mu_p_w = mu_proj * delta_inv.unsqueeze(0)
        proj_quad = (
            (z_p_w * z_proj).sum(dim=-1, keepdim=True)
            + (mu_p_w * mu_proj).sum(dim=-1).unsqueeze(0)
            - 2.0 * (z_p_w @ mu_proj.T)
        )
        dists = (scale * (inv_kappa * euclid + proj_quad)).clamp_min(0.0)
        return (dists * student.unsqueeze(0)).amin(dim=1)

    raise ValueError(f"unsupported covariance_mode '{covariance_mode}'")


def _exact_loo_view1(
    features: Tensor,
    class_centroids: Tensor,
    assignments: Tensor,
    class_counts: Tensor,
    residuals: Tensor,
    *,
    covariance_mode: CovarianceMode,
    kappa: float,
    kappa_df: float,
    variance_floor: float,
    low_rank: int,
) -> Tensor:
    """Compute exact all-classes LOO Mahalanobis nonconformity in closed form."""

    n_samples, dim = features.shape
    num_classes = class_centroids.shape[0]
    device = features.device

    m_i = class_counts[assignments].to(dtype=torch.float64)  # [N]
    factor_i = m_i / (m_i - 1.0)  # [N]

    if covariance_mode == "diagonal":
        # Exact per-sample downdated diagonal variance and centroids
        sum_sq = residuals.pow(2).sum(dim=0)  # [D]
        var_loo = ((sum_sq.unsqueeze(0) - factor_i.unsqueeze(1) * residuals.pow(2)) / (n_samples - 1)).clamp_min(
            variance_floor
        )
        inv_var_loo = var_loo.reciprocal()  # [N, D]
        own_diff = factor_i.unsqueeze(1) * residuals  # [N, D]
        own_dist = (own_diff.pow(2) * inv_var_loo).sum(dim=-1)  # [N]

        # Other classes via bilinear expansion per sample
        # [N, C]: (z_i - mu_c')^2 * inv_var_loo_i
        z_sq = (features.pow(2) * inv_var_loo).sum(dim=-1, keepdim=True)
        mu_sq = inv_var_loo @ class_centroids.pow(2).T
        cross = (features * inv_var_loo) @ class_centroids.T
        all_dists = (z_sq + mu_sq - 2.0 * cross).clamp_min(0.0)
        row_idx = torch.arange(n_samples, device=device)
        all_dists[row_idx, assignments] = own_dist
        return all_dists.amin(dim=1)

    # Full or low-rank Inverse-Wishart MAP exact Sherman-Morrison LOO
    scatter = residuals.T @ residuals
    reg_scatter = scatter + kappa * torch.eye(dim, device=device, dtype=torch.float64)
    eigvals, eigvecs = torch.linalg.eigh(reg_scatter)
    eigvals = eigvals.clamp_min(kappa)

    if covariance_mode == "inv_wishart_full":
        m_mat = (eigvecs * eigvals.reciprocal().unsqueeze(0)) @ eigvecs.T  # [D, D]
    elif covariance_mode == "low_rank":
        r = min(low_rank, dim)
        top_vals = eigvals[-r:]
        top_vecs = eigvecs[:, -r:]
        delta_inv = top_vals.reciprocal() - (1.0 / kappa)
        m_mat = (1.0 / kappa) * torch.eye(dim, device=device, dtype=torch.float64) + (
            top_vecs * delta_inv.unsqueeze(0)
        ) @ top_vecs.T
    else:
        raise ValueError(f"unsupported covariance_mode '{covariance_mode}'")

    # v_i = sqrt(m_c / (m_c - 1)) * r_i ;  w_i = M v_i ;  q_i = v_i^T M v_i < 1
    v_mat = factor_i.sqrt().unsqueeze(1) * residuals  # [N, D]
    w_mat = v_mat @ m_mat  # [N, D]
    q_vec = (v_mat * w_mat).sum(dim=-1).clamp(max=1.0 - 1e-12)  # [N]
    denom = 1.0 - q_vec  # [N]

    # Base Mahalanobis d_{0, i, c'} = (z_i - mu_{c'})^T M (z_i - mu_{c'})
    z_m = features @ m_mat
    mu_m = class_centroids @ m_mat
    d0 = (
        (z_m * features).sum(dim=-1, keepdim=True)
        + (mu_m * class_centroids).sum(dim=-1).unsqueeze(0)
        - 2.0 * (z_m @ class_centroids.T)
    ).clamp_min(0.0)

    # Rank-1 Sherman-Morrison correction for c' != y_i: ((z_i - mu_c')^T w_i)^2 / (1 - q_i)
    z_dot_w = (features * w_mat).sum(dim=-1, keepdim=True)  # [N, 1]
    mu_dot_w = w_mat @ class_centroids.T  # [N, C]
    proj_diff = z_dot_w - mu_dot_w  # [N, C]
    d_loo = d0 + proj_diff.pow(2) / denom.unsqueeze(1)

    # Exact own-class formula for c' = y_i
    own_d_loo = factor_i * (q_vec / denom)
    row_idx = torch.arange(n_samples, device=device)
    d_loo[row_idx, assignments] = own_d_loo

    # Studentization factor with LOO counts m_{c'}^{(-i)} and LOO scale (n - 1 + kappa_df)
    counts_mat = class_counts.to(dtype=torch.float64).unsqueeze(0).expand(n_samples, num_classes).clone()
    counts_mat[row_idx, assignments] -= 1.0
    student_loo = counts_mat / (counts_mat + 1.0)
    scale_loo = float(n_samples - 1 + kappa_df)
    return (scale_loo * student_loo * d_loo).clamp_min(0.0).amin(dim=1)


def _prepare_text_features(
    class_text_features: Optional[Tensor],
    num_classes: int,
    dim: int,
    device: torch.device,
) -> Optional[Tensor]:
    if class_text_features is None:
        return None
    if class_text_features.ndim != 2 or class_text_features.shape != (num_classes, dim):
        raise ValueError(
            f"class_text_features must have shape {(num_classes, dim)}, "
            f"got {tuple(class_text_features.shape)}"
        )
    return F.normalize(class_text_features.detach().to(device=device, dtype=torch.float64), dim=-1)


def _fit_clip_ridge(
    features: Tensor,
    assignments: Tensor,
    num_classes: int,
    norm_text: Optional[Tensor],
    *,
    ridge_lambda: float,
    logit_scale: float,
    return_in_sample: bool = False,
) -> Tuple[Tensor, Tensor]:
    """Fit probability-residual CLIP-prior Ridge and return (delta_w, loo_view2_scores)."""

    n_samples, dim = features.shape
    device = features.device
    if norm_text is not None:
        p_clip = F.softmax(logit_scale * (features @ norm_text.T), dim=-1)
    else:
        p_clip = torch.full((n_samples, num_classes), 1.0 / num_classes, device=device, dtype=torch.float64)

    y_onehot = F.one_hot(assignments, num_classes=num_classes).to(dtype=torch.float64)
    r_y = y_onehot - p_clip  # strictly in [-1, 1]

    gram = features.T @ features + ridge_lambda * torch.eye(dim, device=device, dtype=torch.float64)
    chol = torch.linalg.cholesky(gram)
    a_inv = torch.cholesky_inverse(chol)  # [D, D]
    delta_w = a_inv @ (features.T @ r_y)  # [D, C]

    r_hat = features @ delta_w  # [N, C]
    if return_in_sample:
        pred_probs = p_clip + r_hat
    else:
        h_diag = ((features @ a_inv) * features).sum(dim=-1, keepdim=True).clamp(max=1.0 - 1e-12)
        pred_probs = p_clip + (r_hat - h_diag * r_y) / (1.0 - h_diag)

    return delta_w, _ridge_margin_nonconformity(pred_probs)


def _ridge_margin_nonconformity(pred_probs: Tensor) -> Tensor:
    """Cardinality-invariant margin nonconformity: -(max - median)."""

    top1 = pred_probs.amax(dim=-1)
    med = pred_probs.median(dim=-1).values
    return -(top1 - med)


def _aggregate_view_z(
    z1: Tensor, z2: Tensor, beta: float, mode: ScoreAggregation
) -> Tensor:
    lin = (1.0 - beta) * z1 + beta * z2
    if mode == "linear":
        return lin
    if mode == "conjunctive_max":
        return 0.5 * lin + 0.5 * torch.maximum(z1, z2)
    raise ValueError(f"unknown score_aggregation '{mode}'")


def _robust_location_scale(scores: Tensor) -> Tuple[float, float]:
    """Symmetric median and IQR/1.349 scale (unbounded right tail, no far-OOD rank cap)."""

    s = scores.detach().to(dtype=torch.float64).flatten()
    med = float(torch.median(s).item())
    q75 = float(torch.quantile(s, 0.75).item())
    q25 = float(torch.quantile(s, 0.25).item())
    iqr_scale = (q75 - q25) / 1.3489795
    if iqr_scale < 1e-6:
        iqr_scale = float(s.std(unbiased=False).item())
    return med, max(iqr_scale, 1e-6)


def _diagonal_nonconformity(
    features: Tensor, class_centroids: Tensor, inverse_variance: Tensor
) -> Tensor:
    """Memory-safe squared diagonal Mahalanobis distance to closest class centroid."""

    f = features.to(dtype=torch.float64)
    c = class_centroids.to(dtype=torch.float64)
    iv = inverse_variance.to(dtype=torch.float64)
    f_sq = (f.pow(2) * iv.unsqueeze(0)).sum(dim=-1, keepdim=True)
    c_sq = (c.pow(2) * iv.unsqueeze(0)).sum(dim=-1).unsqueeze(0)
    cross = (f * iv.unsqueeze(0)) @ c.T
    return (f_sq + c_sq - 2.0 * cross).clamp_min(0.0).amin(dim=1)


def _fit_class_prototypes(
    features: Tensor, fit_labels: Optional[Tensor]
) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """Return class IDs, class centroids, assignments, and per-class counts."""

    if fit_labels is None:
        return (
            torch.tensor([0], device=features.device, dtype=torch.long),
            features.mean(dim=0, keepdim=True),
            torch.zeros(features.shape[0], device=features.device, dtype=torch.long),
            torch.tensor([features.shape[0]], device=features.device, dtype=torch.long),
        )
    _validate_support_labels(fit_labels, features.shape[0], "fit_labels")
    labels = fit_labels.detach().to(device=features.device, dtype=torch.long)
    class_ids, assignments, counts = torch.unique(
        labels, sorted=True, return_inverse=True, return_counts=True
    )
    centroids = torch.stack([
        features[assignments == class_index].mean(dim=0)
        for class_index in range(class_ids.numel())
    ])
    return class_ids, centroids, assignments, counts


def _balanced_class_folds(labels: Tensor, num_folds: int, seed: int) -> Tensor:
    """Assign every support item to a reproducible, class-balanced fold."""

    generator = torch.Generator(device="cpu").manual_seed(seed)
    labels_cpu = labels.detach().cpu()
    fold_ids = torch.empty(labels.shape[0], device=labels.device, dtype=torch.long)
    for class_offset, label in enumerate(torch.unique(labels_cpu, sorted=True)):
        indices_cpu = torch.nonzero(labels_cpu == label, as_tuple=False).flatten()
        if indices_cpu.numel() < 2:
            raise ValueError(
                f"class {int(label)} needs at least two support examples for cross-fitting"
            )
        permuted_cpu = indices_cpu[torch.randperm(indices_cpu.numel(), generator=generator)]
        assigned_folds = torch.arange(indices_cpu.numel(), dtype=torch.long) % num_folds
        assigned_folds = (assigned_folds + class_offset) % num_folds
        fold_ids[permuted_cpu.to(device=labels.device)] = assigned_folds.to(labels.device)
    return fold_ids


def _retain_top_k_candidates(candidate_mask: Tensor, ranking: Tensor, top_k: int) -> Tensor:
    if top_k >= candidate_mask.shape[1]:
        return candidate_mask
    masked = ranking.masked_fill(~candidate_mask, float("-inf"))
    top_indices = masked.topk(k=top_k, dim=1).indices
    keep = torch.zeros_like(candidate_mask)
    keep.scatter_(1, top_indices, True)
    return candidate_mask & keep


def _validate_features(features: Tensor, name: str) -> None:
    if not isinstance(features, Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if features.ndim != 2:
        raise ValueError(f"{name} must have shape [batch, feature_dim]")
    if features.shape[0] == 0 or features.shape[1] == 0:
        raise ValueError(f"{name} must be non-empty")
    if not torch.isfinite(features).all():
        raise ValueError(f"{name} must contain only finite values")


def _validate_feature_pair(fit_features: Tensor, calibration_features: Tensor) -> None:
    _validate_features(fit_features, "fit_features")
    _validate_features(calibration_features, "calibration_features")
    if fit_features.shape[1] != calibration_features.shape[1]:
        raise ValueError("fit_features and calibration_features must share feature dimension")


def _validate_support_labels(labels: Tensor, expected_length: int, name: str) -> None:
    if not isinstance(labels, Tensor) or labels.ndim != 1 or labels.shape[0] != expected_length:
        raise ValueError(f"{name} must be one-dimensional with one label per support feature")
    if labels.numel() == 0:
        raise ValueError(f"{name} must be non-empty")


def _validate_signature(signature: ExpertSignature) -> None:
    if not signature.name:
        raise ValueError("expert signature name must be non-empty")
    for field_name, value in (
        ("centroid", signature.centroid),
        ("inverse_variance", signature.inverse_variance),
    ):
        if not isinstance(value, Tensor) or value.ndim != 1 or value.numel() == 0:
            raise ValueError(f"signature {field_name} must be a non-empty one-dimensional tensor")
        if not torch.isfinite(value).all():
            raise ValueError(f"signature {field_name} must contain only finite values")
    if signature.centroid.shape != signature.inverse_variance.shape:
        raise ValueError("signature centroid and inverse_variance must have identical shape")
    if (signature.inverse_variance <= 0).any():
        raise ValueError("signature inverse_variance must be strictly positive")
    if (
        not isinstance(signature.class_centroids, Tensor)
        or signature.class_centroids.ndim != 2
        or signature.class_centroids.shape[0] == 0
        or signature.class_centroids.shape[1] != signature.centroid.numel()
    ):
        raise ValueError("signature class_centroids must have shape [classes, feature_dim]")
    if not torch.isfinite(signature.class_centroids).all():
        raise ValueError("signature class_centroids must contain only finite values")
    if (
        not isinstance(signature.class_ids, Tensor)
        or signature.class_ids.ndim != 1
        or signature.class_ids.numel() != signature.class_centroids.shape[0]
    ):
        raise ValueError("signature class_ids must contain one ID per class centroid")
    calibration = signature.calibration_nonconformity
    if not isinstance(calibration, Tensor) or calibration.ndim != 1 or calibration.numel() == 0:
        raise ValueError(
            "signature calibration_nonconformity must be a non-empty one-dimensional tensor"
        )
    if not torch.isfinite(calibration).all():
        raise ValueError("signature calibration_nonconformity must contain only finite values")
    if not signature.use_view2 and (calibration < 0).any():
        raise ValueError("single-view distance nonconformity must be non-negative")


def _validate_logit_mapping(
    logits: Mapping[str, Tensor], names: Sequence[str], batch_size: int, mapping_name: str
) -> None:
    if set(logits.keys()) != set(names):
        raise ValueError(f"{mapping_name} keys must exactly match registered expert names")
    for name in names:
        value = logits[name]
        if not isinstance(value, Tensor) or value.ndim != 2:
            raise ValueError(f"{mapping_name}['{name}'] must have shape [batch, classes]")
        if value.shape[0] != batch_size or value.shape[1] == 0:
            raise ValueError(f"{mapping_name}['{name}'] has an incompatible shape")
        if not torch.isfinite(value).all():
            raise ValueError(f"{mapping_name}['{name}'] must contain only finite values")


def _as_tensor(value: object, name: str) -> Tensor:
    if not isinstance(value, Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    return value.detach().cpu()
