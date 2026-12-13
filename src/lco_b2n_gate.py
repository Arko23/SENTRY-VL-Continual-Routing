"""Level-2 Intra-Domain Leave-Class-Out (LCO) Gate for Generalized Base-to-Novel (G-B2N).

Implements strictly inductive arbitration between an adapted specialist branch
(e.g., official MMRL++ ``logits_fusion``) and a generalizable branch (official
MMRL++ ``logits_cls``) over a unified Base + Novel vocabulary, without ever
accessing real Novel images or test-stream statistics.

References:
- COSMO: Atzmon & Chechik, CVPR 2019 (gating via held-out seen classes).
- Calibrated Stacking: Chao et al., ECCV 2016 (GZSL seen-class margin offset).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression
import torch
import torch.nn.functional as F

from .selective_routing import ExpertSignature


Tensor = torch.Tensor


def partition_base_classes_lco(
    base_class_ids: Sequence[int],
    *,
    num_folds: Optional[int] = None,
    seed: int = 42,
) -> List[Tuple[List[int], List[int]]]:
    """Deterministically partition Base classes into (Pseudo-Base, Pseudo-Novel) folds.

    Small-class safeguard (v2.3): when ``len(base_class_ids) < 10`` (e.g.,
    EuroSAT with 5 Base classes), defaults to Leave-One-Class-Out (``len`` folds)
    to prevent high-variance 2-class folds. Otherwise defaults to 2-fold LCO.
    """

    unique_ids = sorted({int(c) for c in base_class_ids})
    n_base = len(unique_ids)
    if n_base < 2:
        raise ValueError(f"need at least 2 base classes for LCO, got {n_base}")

    resolved_folds = num_folds if num_folds is not None else (n_base if n_base < 10 else 2)
    if resolved_folds < 2 or resolved_folds > n_base:
        raise ValueError(f"num_folds must lie in [2, {n_base}], got {resolved_folds}")

    rng = np.random.default_rng(seed)
    shuffled = list(unique_ids)
    rng.shuffle(shuffled)

    buckets: List[List[int]] = [[] for _ in range(resolved_folds)]
    for idx, cls_id in enumerate(shuffled):
        buckets[idx % resolved_folds].append(cls_id)

    folds: List[Tuple[List[int], List[int]]] = []
    for holdout_idx in range(resolved_folds):
        pseudo_novel = sorted(buckets[holdout_idx])
        pseudo_base = sorted(
            c for i, b in enumerate(buckets) if i != holdout_idx for c in b
        )
        folds.append((pseudo_base, pseudo_novel))
    return folds


def _harmonic_mean(a: float, b: float) -> float:
    return (2.0 * a * b / (a + b)) if (a + b) > 0 else 0.0


def compute_semantic_text_margin(
    features: Tensor,
    text_features_all: Tensor,
    base_mask: Tensor,
) -> Tensor:
    """Top-1 cosine margin between Base class prompts and Novel class prompts."""

    z = F.normalize(features.detach().float(), dim=-1)
    w = F.normalize(text_features_all.detach().float().to(z.device), dim=-1)
    sims = z @ w.T
    bm = base_mask.to(device=z.device, dtype=torch.bool)
    if not bm.any() or bm.all():
        raise ValueError("base_mask must contain both True (base) and False (novel) entries")
    top_base = sims[:, bm].amax(dim=-1)
    top_novel = sims[:, ~bm].amax(dim=-1)
    return top_base - top_novel


def compute_cls_b2n_margin(
    logits_cls_all: Tensor,
    base_mask: Tensor,
    *,
    scale_div: float = 100.0,
) -> Tensor:
    """Domain-adapted MMRL++ logits_cls Base-vs-Novel top-1 margin (cardinality-symmetric)."""

    c_all = logits_cls_all.detach().float()
    bm = base_mask.to(device=c_all.device, dtype=torch.bool)
    if not bm.any() or bm.all():
        raise ValueError("base_mask must contain both True (base) and False (novel) entries")
    top_base = c_all[:, bm].amax(dim=-1)
    top_novel = c_all[:, ~bm].amax(dim=-1)
    return (top_base - top_novel) / float(scale_div)


def compute_fusion_peak_gap(
    logits_fusion_base: Tensor,
    logits_cls_all: Tensor,
    base_mask: Tensor,
    *,
    scale_div: float = 100.0,
) -> Tensor:
    """Matched-cardinality peak sharpness excess of fusion over cls on Base slots.

    Evaluated on identical Base columns (Y_PB in LCO, Y_B at test), so C-dependent
    baseline shifts cancel out cleanly between fusion and cls.
    """

    f_base = logits_fusion_base.detach().float()
    c_all = logits_cls_all.detach().float().to(f_base.device)
    bm = base_mask.to(device=f_base.device, dtype=torch.bool)
    c_base = c_all[:, bm]
    f_peak = f_base.amax(dim=-1) - f_base.mean(dim=-1)
    c_peak = c_base.amax(dim=-1) - c_base.mean(dim=-1)
    return (f_peak - c_peak) / float(scale_div)


def _extract_gate_feature_matrix(
    *,
    geo_nonconformity: Tensor,
    text_margin: Tensor,
    logits_fusion_base: Optional[Tensor],
    logits_cls_all: Optional[Tensor],
    base_mask: Optional[Tensor],
    feature_mode: str,
) -> Tensor:
    f1 = -geo_nonconformity.detach().float()
    f2 = text_margin.detach().float().to(f1.device)
    if feature_mode == "2feat":
        return torch.stack([f1, f2], dim=1)
    if feature_mode == "4feat":
        if logits_fusion_base is None or logits_cls_all is None or base_mask is None:
            raise ValueError("4feat mode requires logits_fusion_base, logits_cls_all, and base_mask")
        f3 = compute_cls_b2n_margin(logits_cls_all, base_mask).to(f1.device)
        f4 = compute_fusion_peak_gap(logits_fusion_base, logits_cls_all, base_mask).to(f1.device)
        return torch.stack([f1, f2, f3, f4], dim=1)
    raise ValueError(f"unknown gate_feature_mode '{feature_mode}'")


@dataclass
class LCOFoldRecord:
    """Out-of-fold validation bundle collected from one real LCO MMRL++ fold.

    All samples in this record belong strictly to Base training classes
    (split into Pseudo-Base vs. Pseudo-Novel); zero real Novel or test samples
    are ever permitted here.
    """

    features: Tensor  # [N_fold, D] frozen CLIP features
    logits_fusion_base: Tensor  # [N_fold, |Y_PB|] adapted MMRL++ logits on Pseudo-Base
    logits_cls_all: Tensor  # [N_fold, |Y_B|] generalizable MMRL++ logits on Pseudo-Base+Novel
    targets: Tensor  # [N_fold] ground-truth local indices in [0, |Y_B|)
    pseudo_base_mask: Tensor  # [|Y_B|] bool mask identifying Pseudo-Base classes
    geo_nonconformity: Tensor  # [N_fold] Pseudo-Base signature View-1 distance
    text_margin: Tensor  # [N_fold] top-1 cosine margin (Pseudo-Base - Pseudo-Novel)


@dataclass
class LCOBaseNovelGate:
    """Strictly inductive Level-2 Base-vs-Novel arbitration gate (v2.5).

    Learns temperature T_t, calibrated stacking margin delta_t, gate amplitude
    gamma_t, branch blending weight blend_alpha_t, and a strictly Base-Only
    cross-fitted logistic gate g_t(z) exclusively from LCO out-of-fold records.
    Supports both v2.4 2-signal frozen features (``gate_feature_mode="2feat"``)
    and v2.5 4-signal multimodal Base-Only features (``gate_feature_mode="4feat"``).
    All feature scalers and parameters are frozen after ``fit_from_lco_records``.
    """

    temperature: float = 1.0
    stacking_delta: float = 0.0
    gate_gamma: float = 0.0
    blend_alpha: float = 0.0
    gate_feature_mode: str = "2feat"
    gate_arbitration: str = "bounded_prob"
    gate_coef: Tensor = field(default_factory=lambda: torch.zeros(2, dtype=torch.float32))
    gate_intercept: float = 0.0
    feat_mean: Tensor = field(default_factory=lambda: torch.zeros(2, dtype=torch.float32))
    feat_std: Tensor = field(default_factory=lambda: torch.ones(2, dtype=torch.float32))
    use_gate: bool = True
    normalize_geo_z: bool = False
    fitted: bool = False
    metadata: Dict[str, object] = field(default_factory=dict)

    @classmethod
    def fit_from_lco_records(
        cls,
        records: Sequence[LCOFoldRecord],
        *,
        temp_grid: Sequence[float] = (1.0,),
        delta_grid: Sequence[float] = tuple(np.linspace(-2.0, 12.0, 29).tolist()),
        gamma_grid: Sequence[float] = (0.0, 0.5, 1.0, 1.5, 2.5, 4.0, 6.0),
        blend_alpha_grid: Sequence[float] = (0.0,),
        gate_feature_mode: str = "2feat",
        gate_arbitration: str = "bounded_prob",
        use_gate: bool = True,
        normalize_geo_z: bool = False,
        l2_c: float = 0.5,
        calibration_objective: str = "soft_hm",
    ) -> "LCOBaseNovelGate":
        """Calibrate (T_t, delta_t, gamma_t, blend_alpha_t, g_t) strictly on LCO folds.

        Cross-fits the logistic gate across LCO folds when ``len(records) >= 2``
        so Step-2 grid search uses strictly out-of-fold gate probabilities
        (eliminating in-sample gate overconfidence).
        """

        if not records:
            raise ValueError("at least one LCOFoldRecord is required")
        if calibration_objective not in ("soft_hm", "hard_hm", "hybrid_hm"):
            raise ValueError(
                f"calibration_objective must be 'soft_hm', 'hard_hm', or 'hybrid_hm', got {calibration_objective!r}"
            )
        if gate_feature_mode not in ("2feat", "4feat"):
            raise ValueError(f"gate_feature_mode must be '2feat' or '4feat', got {gate_feature_mode!r}")
        if gate_arbitration not in ("bounded_prob", "log_odds"):
            raise ValueError(
                f"gate_arbitration must be 'bounded_prob' or 'log_odds', got {gate_arbitration!r}"
            )

        # Step 1: Collect strictly Base-Only LCO gate features per fold
        raw_x_parts, is_pb_parts = [], []
        for rec in records:
            bm = rec.pseudo_base_mask.bool()
            is_pb = bm[rec.targets.long()]
            feats_mat = _extract_gate_feature_matrix(
                geo_nonconformity=rec.geo_nonconformity,
                text_margin=rec.text_margin,
                logits_fusion_base=rec.logits_fusion_base,
                logits_cls_all=rec.logits_cls_all,
                base_mask=bm,
                feature_mode=gate_feature_mode,
            )
            raw_x_parts.append(feats_mat.cpu())
            is_pb_parts.append(is_pb.long().cpu())

        x_all = torch.cat(raw_x_parts, dim=0)
        y_is_pb = torch.cat(is_pb_parts, dim=0)
        n_feat = int(x_all.shape[1])
        feat_mean = x_all.mean(dim=0)
        feat_std = x_all.std(dim=0, unbiased=False).clamp_min(1e-6)
        x_std = ((x_all - feat_mean) / feat_std).numpy()
        y_np = y_is_pb.numpy()

        # Small-sample L2 safeguard for 4-signal gate (e.g., EuroSAT 160 LCO samples across 5 folds)
        eff_c = min(float(l2_c), 0.25) if (n_feat > 2 and int(x_all.shape[0]) <= 160) else float(l2_c)

        if use_gate and len(np.unique(y_np)) == 2:
            clf = LogisticRegression(C=eff_c, class_weight="balanced", max_iter=500, random_state=42)
            clf.fit(x_std, y_np)
            gate_coef = torch.tensor(clf.coef_[0], dtype=torch.float32)
            gate_intercept = float(clf.intercept_[0])
        else:
            gate_coef = torch.zeros(n_feat, dtype=torch.float32)
            gate_intercept = 0.0

        # Cross-fit out-of-fold gate logits & probabilities across LCO folds for unbiased Step-2 selection
        fold_gates: List[Tensor] = []
        fold_logits: List[Tensor] = []
        n_folds = len(records)
        for f_idx, pair in enumerate(raw_x_parts):
            if not use_gate:
                fold_gates.append(torch.full((pair.shape[0],), 1.0, dtype=torch.float32))
                fold_logits.append(torch.zeros((pair.shape[0],), dtype=torch.float32))
                continue
            if n_folds >= 2:
                x_tr = torch.cat([raw_x_parts[j] for j in range(n_folds) if j != f_idx], dim=0)
                y_tr = torch.cat([is_pb_parts[j] for j in range(n_folds) if j != f_idx], dim=0)
                y_tr_np = y_tr.numpy()
                if len(np.unique(y_tr_np)) == 2:
                    mu_f = x_tr.mean(dim=0)
                    sd_f = x_tr.std(dim=0, unbiased=False).clamp_min(1e-6)
                    c_fold = min(float(l2_c), 0.25) if (n_feat > 2 and int(x_tr.shape[0]) <= 160) else float(l2_c)
                    clf_f = LogisticRegression(
                        C=c_fold, class_weight="balanced", max_iter=500, random_state=42
                    )
                    clf_f.fit(((x_tr - mu_f) / sd_f).numpy(), y_tr_np)
                    w_f = torch.tensor(clf_f.coef_[0], dtype=torch.float32)
                    b_f = float(clf_f.intercept_[0])
                    raw_f = (((pair - mu_f) / sd_f) @ w_f + b_f).clamp(-6.0, 6.0)
                    fold_logits.append(raw_f)
                    fold_gates.append(torch.sigmoid(raw_f))
                    continue
            z_std = (pair - feat_mean) / feat_std
            raw_z = (z_std @ gate_coef + gate_intercept).clamp(-6.0, 6.0)
            fold_logits.append(raw_z)
            fold_gates.append(torch.sigmoid(raw_z))

        # Step 2: Grid-search (T_t, delta_t, gamma_t, blend_alpha_t) maximizing pooled LCO HM
        # Fixed Calibrated Stacking (use_gate=False) locks gamma=0 and blend_alpha=0.
        resolved_gammas = tuple(float(gv) for gv in gamma_grid) if use_gate else (0.0,)
        resolved_blends = tuple(float(bv) for bv in blend_alpha_grid) if use_gate else (0.0,)

        cached_folds = []
        for rec, g, lg in zip(records, fold_gates, fold_logits):
            bm = rec.pseudo_base_mask.cpu().bool()
            c_all = rec.logits_cls_all.cpu().float()
            f_base = rec.logits_fusion_base.cpu().float()
            targets = rec.targets.cpu().long()
            is_pb = bm[targets]
            f_centered = f_base - f_base.mean(dim=-1, keepdim=True)
            cls_base = c_all[:, bm]
            cls_base_mean = cls_base.mean(dim=-1, keepdim=True)
            g_col = g.unsqueeze(-1)
            gate_signal = lg.unsqueeze(-1) if gate_arbitration == "log_odds" else (2.0 * g - 1.0).unsqueeze(-1)
            cached_folds.append((bm, c_all, cls_base, f_centered, cls_base_mean, targets, is_pb, g_col, gate_signal))

        best_score = -1.0
        best_hard_hm = -1.0
        best_soft_hm = -1.0
        best_quad = (1.0, 0.0, 0.0, 0.0)
        best_pb_acc, best_pn_acc = 0.0, 0.0

        for temp in temp_grid:
            temp_f = float(temp)
            aligned_by_fold = []
            for bm, c_all, cls_base, f_centered, cls_base_mean, targets, is_pb, g_col, centered_gate in cached_folds:
                aligned_f = f_centered / temp_f + cls_base_mean
                row_idx = torch.arange(targets.shape[0], dtype=torch.long)
                aligned_by_fold.append((bm, c_all, cls_base, aligned_f, targets, is_pb, g_col, centered_gate, row_idx))

            for blend_a in resolved_blends:
                for gamma in resolved_gammas:
                    for delta in delta_grid:
                        pb_correct, pb_total = 0, 0
                        pn_correct, pn_total = 0, 0
                        pb_soft_sum, pn_soft_sum = 0.0, 0.0
                        delta_f = float(delta)
                        for bm, c_all, cls_base, aligned_f, targets, is_pb, g_col, centered_gate, row_idx in aligned_by_fold:
                            combined = c_all.clone()
                            if blend_a > 0.0:
                                mix_w = (1.0 - blend_a) + blend_a * g_col
                                base_branch = mix_w * aligned_f + (1.0 - mix_w) * cls_base
                            else:
                                base_branch = aligned_f
                            combined[:, bm] = base_branch - delta_f + gamma * centered_gate
                            preds = combined.argmax(dim=-1)
                            is_pn = ~is_pb
                            if calibration_objective != "hard_hm":
                                true_probs = F.softmax(combined, dim=-1)[row_idx, targets]
                            else:
                                true_probs = None
                            if is_pb.any():
                                pb_correct += int((preds[is_pb] == targets[is_pb]).sum().item())
                                pb_total += int(is_pb.sum().item())
                                if true_probs is not None:
                                    pb_soft_sum += float(true_probs[is_pb].sum().item())
                            if is_pn.any():
                                pn_correct += int((preds[is_pn] == targets[is_pn]).sum().item())
                                pn_total += int(is_pn.sum().item())
                                if true_probs is not None:
                                    pn_soft_sum += float(true_probs[is_pn].sum().item())

                        pb_acc = pb_correct / max(1, pb_total)
                        pn_acc = pn_correct / max(1, pn_total)
                        hard_hm = _harmonic_mean(pb_acc, pn_acc)
                        if calibration_objective == "hard_hm":
                            soft_hm = hard_hm
                            score = hard_hm
                        else:
                            pb_soft = pb_soft_sum / max(1, pb_total)
                            pn_soft = pn_soft_sum / max(1, pn_total)
                            soft_hm = _harmonic_mean(pb_soft, pn_soft)
                            score = soft_hm if calibration_objective == "soft_hm" else 0.5 * (hard_hm + soft_hm)

                        reg_cur = abs(delta_f) + abs(temp_f - 1.0) + 0.05 * abs(gamma) + 0.05 * abs(blend_a)
                        reg_best = (
                            abs(best_quad[1])
                            + abs(best_quad[0] - 1.0)
                            + 0.05 * abs(best_quad[2])
                            + 0.05 * abs(best_quad[3])
                        )
                        if score > best_score + 1e-9 or (abs(score - best_score) <= 1e-9 and reg_cur < reg_best):
                            best_score = score
                            best_hard_hm = hard_hm
                            best_soft_hm = soft_hm
                            best_quad = (temp_f, delta_f, float(gamma), float(blend_a))
                            best_pb_acc, best_pn_acc = pb_acc, pn_acc

        return cls(
            temperature=best_quad[0],
            stacking_delta=best_quad[1],
            gate_gamma=best_quad[2],
            blend_alpha=best_quad[3],
            gate_feature_mode=gate_feature_mode,
            gate_arbitration=gate_arbitration,
            gate_coef=gate_coef,
            gate_intercept=gate_intercept,
            feat_mean=feat_mean,
            feat_std=feat_std,
            use_gate=use_gate,
            normalize_geo_z=normalize_geo_z,
            fitted=True,
            metadata={
                "num_lco_folds": len(records),
                "lco_pseudo_base_acc": round(100.0 * best_pb_acc, 2),
                "lco_pseudo_novel_acc": round(100.0 * best_pn_acc, 2),
                "lco_hm": round(100.0 * best_hard_hm, 2),
                "lco_soft_hm": round(100.0 * best_soft_hm, 2),
                "calibration_objective": calibration_objective,
                "normalize_geo_z": bool(normalize_geo_z),
                "gate_gamma": float(best_quad[2]),
                "blend_alpha": float(best_quad[3]),
                "gate_feature_mode": gate_feature_mode,
                "gate_arbitration": gate_arbitration,
            },
        )

    def _gate_logit_and_prob(
        self,
        features: Tensor,
        base_signature: ExpertSignature,
        text_features_all: Tensor,
        base_mask: Tensor,
        *,
        logits_fusion_base: Optional[Tensor] = None,
        logits_cls_all: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Tensor]:
        """Compute strictly read-only (clamped_logit, gate_prob) for Base membership."""

        if not self.fitted:
            raise RuntimeError("LCOBaseNovelGate must be fitted before inference")
        if not self.use_gate:
            zeros = torch.zeros(features.shape[0], device=features.device, dtype=torch.float32)
            ones = torch.ones(features.shape[0], device=features.device, dtype=torch.float32)
            return zeros, ones

        geo = base_signature.view1_nonconformity(features).to(features.device).float()
        if self.normalize_geo_z:
            scale = max(float(base_signature.loo_view1_scale), 1e-6)
            geo = (geo - float(base_signature.loo_view1_median)) / scale
        margin = compute_semantic_text_margin(features, text_features_all, base_mask)
        feats_mat = _extract_gate_feature_matrix(
            geo_nonconformity=geo,
            text_margin=margin,
            logits_fusion_base=logits_fusion_base,
            logits_cls_all=logits_cls_all,
            base_mask=base_mask,
            feature_mode=self.gate_feature_mode,
        ).to(features.device)
        mean = self.feat_mean.to(features.device)
        std = self.feat_std.to(features.device)
        coef = self.gate_coef.to(features.device)
        raw_logit = (((feats_mat - mean) / std) @ coef + self.gate_intercept).clamp(-6.0, 6.0)
        return raw_logit, torch.sigmoid(raw_logit)

    def gate_probability(
        self,
        features: Tensor,
        base_signature: ExpertSignature,
        text_features_all: Tensor,
        base_mask: Tensor,
        *,
        logits_fusion_base: Optional[Tensor] = None,
        logits_cls_all: Optional[Tensor] = None,
    ) -> Tensor:
        """Compute strictly read-only Base membership gate g_t(z) in (0, 1)."""

        _, g = self._gate_logit_and_prob(
            features,
            base_signature,
            text_features_all,
            base_mask,
            logits_fusion_base=logits_fusion_base,
            logits_cls_all=logits_cls_all,
        )
        return g

    def predict_logits(
        self,
        features: Tensor,
        logits_fusion_base: Tensor,
        logits_cls_all: Tensor,
        base_mask: Tensor,
        base_signature: ExpertSignature,
        text_features_all: Tensor,
    ) -> Tuple[Tensor, Tensor]:
        """Return (unified_logits, gate_prob) over all Base + Novel classes (read-only)."""

        raw_logit, g = self._gate_logit_and_prob(
            features,
            base_signature,
            text_features_all,
            base_mask,
            logits_fusion_base=logits_fusion_base,
            logits_cls_all=logits_cls_all,
        )
        combined = _combine_branch_logits(
            logits_fusion_base=logits_fusion_base.float(),
            logits_cls_all=logits_cls_all.float(),
            base_mask=base_mask.bool(),
            gate_prob=g,
            temperature=self.temperature,
            stacking_delta=self.stacking_delta,
            gate_logit=raw_logit,
            gate_gamma=self.gate_gamma,
            blend_alpha=self.blend_alpha,
            gate_arbitration=self.gate_arbitration,
        )
        return combined, g

    def state_dict(self) -> Dict[str, object]:
        return {
            "temperature": self.temperature,
            "stacking_delta": self.stacking_delta,
            "gate_gamma": self.gate_gamma,
            "blend_alpha": self.blend_alpha,
            "gate_feature_mode": self.gate_feature_mode,
            "gate_arbitration": self.gate_arbitration,
            "gate_coef": self.gate_coef.detach().cpu(),
            "gate_intercept": self.gate_intercept,
            "feat_mean": self.feat_mean.detach().cpu(),
            "feat_std": self.feat_std.detach().cpu(),
            "use_gate": self.use_gate,
            "normalize_geo_z": self.normalize_geo_z,
            "fitted": self.fitted,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_state_dict(cls, state: Mapping[str, object]) -> "LCOBaseNovelGate":
        return cls(
            temperature=float(state["temperature"]),
            stacking_delta=float(state["stacking_delta"]),
            gate_gamma=float(state.get("gate_gamma", 0.0)),
            blend_alpha=float(state.get("blend_alpha", 0.0)),
            gate_feature_mode=str(state.get("gate_feature_mode", "2feat")),
            gate_arbitration=str(state.get("gate_arbitration", "bounded_prob")),
            gate_coef=state["gate_coef"].detach().cpu().float(),  # type: ignore[union-attr]
            gate_intercept=float(state["gate_intercept"]),
            feat_mean=state["feat_mean"].detach().cpu().float(),  # type: ignore[union-attr]
            feat_std=state["feat_std"].detach().cpu().float(),  # type: ignore[union-attr]
            use_gate=bool(state["use_gate"]),
            normalize_geo_z=bool(state.get("normalize_geo_z", False)),
            fitted=bool(state["fitted"]),
            metadata=dict(state.get("metadata", {})),
        )


def _combine_branch_logits(
    *,
    logits_fusion_base: Tensor,
    logits_cls_all: Tensor,
    base_mask: Tensor,
    gate_prob: Tensor,
    temperature: float,
    stacking_delta: float,
    gate_logit: Optional[Tensor] = None,
    gate_gamma: float = 0.0,
    blend_alpha: float = 0.0,
    gate_arbitration: str = "bounded_prob",
) -> Tensor:
    """Align adapted fusion logits on Base slots and apply Bayes gate arbitration.

    Supports both:
    - ``gate_arbitration="bounded_prob"`` (v2.4): bounded ramp ``gamma * (2*g - 1)``.
    - ``gate_arbitration="log_odds"`` (v2.5): unsaturated Bayesian log-odds
      ``gamma * logit_g(z)`` (clamped to ``[-6, +6]``), eliminating ceiling saturation
      on high-AUROC domains while staying near zero on uncertain samples.
    Strictly nests Fixed Calibrated Stacking (``gamma = 0, blend_alpha = 0``).
    """

    device = logits_cls_all.device
    bm = base_mask.to(device=device, dtype=torch.bool)
    f_base = logits_fusion_base.to(device=device, dtype=torch.float32)
    c_all = logits_cls_all.to(device=device, dtype=torch.float32)
    g = gate_prob.to(device=device, dtype=torch.float32).unsqueeze(-1)

    if f_base.shape[1] != int(bm.sum().item()):
        raise ValueError(
            f"logits_fusion_base has {f_base.shape[1]} columns, expected {int(bm.sum().item())}"
        )

    cls_base = c_all[:, bm]
    aligned_fusion = (f_base - f_base.mean(dim=-1, keepdim=True)) / temperature + cls_base.mean(
        dim=-1, keepdim=True
    )
    if float(blend_alpha) > 0.0:
        ba = float(blend_alpha)
        mix_w = (1.0 - ba) + ba * g
        base_branch = mix_w * aligned_fusion + (1.0 - mix_w) * cls_base
    else:
        base_branch = aligned_fusion

    if gate_arbitration == "log_odds":
        if gate_logit is not None:
            gate_signal = gate_logit.to(device=device, dtype=torch.float32).clamp(-6.0, 6.0).unsqueeze(-1)
        else:
            p_clamped = g.clamp(1e-4, 1.0 - 1e-4)
            gate_signal = torch.log(p_clamped / (1.0 - p_clamped)).clamp(-6.0, 6.0)
    elif gate_arbitration == "bounded_prob":
        gate_signal = 2.0 * g - 1.0  # bounded in [-1, +1]
    else:
        raise ValueError(f"unknown gate_arbitration '{gate_arbitration}'")

    out = c_all.clone()
    out[:, bm] = base_branch - float(stacking_delta) + float(gate_gamma) * gate_signal
    return out


def predict_leak_free_phase4_margin(
    features: Tensor,
    logits_fusion_base: Tensor,
    logits_cls_all: Tensor,
    base_mask: Tensor,
    text_features_all: Tensor,
    *,
    fixed_temperature: float = 1.0,
    logit_scale: float = 25.0,
) -> Tensor:
    """Honest, leak-free re-run of Phase 4 raw top-1 text-margin routing.

    Explicitly forbids test-stream ``T_calib`` bisection fitting.
    """

    margin = compute_semantic_text_margin(features, text_features_all, base_mask)
    w_base = torch.sigmoid(logit_scale * margin).unsqueeze(-1)
    bm = base_mask.to(device=logits_cls_all.device, dtype=torch.bool)
    p_base = F.softmax(logits_fusion_base.to(logits_cls_all.device).float() / fixed_temperature, dim=-1)
    p_novel = F.softmax(logits_cls_all[:, ~bm].float(), dim=-1)

    probs = torch.zeros_like(logits_cls_all, dtype=torch.float32)
    probs[:, bm] = w_base * p_base
    probs[:, ~bm] = (1.0 - w_base) * p_novel
    return probs
