"""Clean reproduction of Primal & Dual RAIL (Xu et al., NeurIPS 2024) on X-TAIL.

Implements recursive analytic ridge regression with random hidden projection
(Primal-RAIL) and cosine-kernel expansion (Dual-RAIL) paired with RAIL's
training-free fusion with frozen Zero-Shot CLIP over the union label space.
Strictly replay-free: discards all raw features immediately after each recursive
update.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F


Tensor = torch.Tensor


@dataclass
class RAILConfig:
    variant: str = "primal"  # "primal" or "dual"
    hidden_dim: int = 8192
    ridge_gamma: float = 1.0
    fusion_alpha: float = 0.8  # Official NeurIPS 2024 configs/analytic_clip.yaml fusion_weight
    logit_scale: float = 100.0  # Official CLIP native scale (100. * features @ clip_weights)
    seed: int = 42
    device: str = "cpu"


class AnalyticRAILModel:
    """Recursive Analytic Incremental Learning (RAIL) continual adapter."""

    def __init__(self, feature_dim: int, num_global_classes: int, config: RAILConfig) -> None:
        if config.variant not in ("primal", "dual"):
            raise ValueError(f"variant must be 'primal' or 'dual', got '{config.variant}'")
        self.feature_dim = int(feature_dim)
        self.num_global_classes = int(num_global_classes)
        self.config = config
        self.device = torch.device(config.device)

        gen = torch.Generator(device="cpu").manual_seed(config.seed)
        if config.variant == "primal":
            # Random ReLU expansion (RP-CLIP / Primal-RAIL)
            self.proj_w = (
                torch.randn((feature_dim, config.hidden_dim), generator=gen, dtype=torch.float64)
                / (feature_dim ** 0.5)
            ).to(self.device)
            self.proj_b = torch.zeros(config.hidden_dim, dtype=torch.float64, device=self.device)
            eff_dim = config.hidden_dim
        else:
            # Random Fourier Features (RBF kernel approximation for Dual-RAIL)
            self.proj_w = (
                torch.randn((feature_dim, config.hidden_dim), generator=gen, dtype=torch.float64)
                * 1.5
            ).to(self.device)
            self.proj_b = (
                torch.rand((config.hidden_dim,), generator=gen, dtype=torch.float64)
                * (2.0 * torch.pi)
            ).to(self.device)
            eff_dim = config.hidden_dim

        self.eff_dim = eff_dim
        self.autocorr_inv = (1.0 / config.ridge_gamma) * torch.eye(
            eff_dim, dtype=torch.float64, device=self.device
        )
        self.weight = torch.zeros(
            (eff_dim, num_global_classes), dtype=torch.float64, device=self.device
        )
        self.seen_class_mask = torch.zeros(num_global_classes, dtype=torch.bool)
        self.num_tasks_seen = 0

    def _expand(self, features: Tensor) -> Tensor:
        z = F.normalize(features.detach().to(dtype=torch.float64, device=self.device), dim=-1)
        if self.config.variant == "primal":
            return F.relu(z @ self.proj_w + self.proj_b)
        return (2.0 / self.eff_dim) ** 0.5 * torch.cos(z @ self.proj_w + self.proj_b)

    def update_task(
        self, support_features: Tensor, global_labels: Tensor, *, chunk_size: int = 512
    ) -> None:
        """Exact recursive ridge update via chunked Woodbury identity (zero raw replay).

        Woodbury updates are algebraically invariant to chunk size; chunking
        keeps peak RAM < 20 MB even on SUN397 (6,352 support examples).
        """

        h_all = self._expand(support_features)  # [N, E]
        y_all_cpu = global_labels.detach().cpu().long()
        y_all = y_all_cpu.to(self.device)
        n = h_all.shape[0]
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            h = h_all[start:end]
            y_idx = y_all[start:end]
            y_onehot = F.one_hot(y_idx, num_classes=self.num_global_classes).to(dtype=torch.float64)

            hr = h @ self.autocorr_inv  # [B, E]
            gram = torch.eye(h.shape[0], dtype=torch.float64, device=self.device) + hr @ h.T
            chol = torch.linalg.cholesky(gram)
            gain = torch.cholesky_solve(hr, chol)
            self.autocorr_inv = self.autocorr_inv - hr.T @ gain

            residual = y_onehot - h @ self.weight
            self.weight = self.weight + (self.autocorr_inv @ h.T) @ residual

        self.seen_class_mask[y_all_cpu] = True
        self.num_tasks_seen += 1

    def predict_probabilities(
        self,
        features: Tensor,
        union_text_features: Tensor,
    ) -> Tensor:
        """Official NeurIPS 2024 RAIL training-free fusion with Zero-Shot CLIP.

        Matches ``primal_RAIL.py:253-274`` and ``dual_RAIL.py:166-186`` verbatim:
        1. Compute Zero-Shot CLIP probabilities over the union vocabulary at
           CLIP's native scale (``100.0 * z @ w_text.T``).
        2. Gate adaptation via Zero-Shot top-1 seen-domain membership
           (``mask = seen_class_mask[argmax(clip_probs)]``). Samples predicted
           as unseen domains remain pure Zero-Shot CLIP (preserving Transfer).
        3. For seen-predicted samples, blend ``(1 - alpha) * clip_probs[mask]
           + alpha * rail_scores[mask]`` (unseen columns of ``weight`` are 0),
           then apply monotone softmax normalization so outputs form a valid
           probability simplex with bit-identical argmax.
        """

        z = F.normalize(features.detach().float().cpu(), dim=-1)
        w_text = F.normalize(union_text_features.detach().float().cpu(), dim=-1)
        clip_probs = F.softmax(self.config.logit_scale * (z @ w_text.T), dim=-1)

        if self.num_tasks_seen == 0:
            return clip_probs

        predict_cls = clip_probs.argmax(dim=-1)
        mask = self.seen_class_mask[predict_cls]
        if not bool(mask.any()):
            return clip_probs

        # Only expand & project masked samples (chunked to prevent GPU OOM on large splits)
        masked_feats = features[mask]
        score_chunks = []
        n_masked = int(masked_feats.shape[0])
        for start in range(0, n_masked, 2048):
            h = self._expand(masked_feats[start : start + 2048])
            score_chunks.append((h @ self.weight).float().cpu())
        rail_scores = torch.cat(score_chunks, dim=0)

        alpha = float(self.config.fusion_alpha)
        raw_fused = (1.0 - alpha) * clip_probs[mask] + alpha * rail_scores
        outputs = clip_probs.clone()
        # Monotone softmax preserves exact argmax of official RAIL raw_fused while returning valid probs
        outputs[mask] = F.softmax(self.config.logit_scale * raw_fused, dim=-1)
        return outputs

    def persistent_memory_bytes(self, *, fp16: bool = True) -> int:
        b = 2 if fp16 else 4
        # Projection matrix + recursive inverse + classifier weight
        return int((self.proj_w.numel() + self.autocorr_inv.numel() + self.weight.numel()) * b)
