"""Automated ID-vs-OOD vocabulary contamination sanitizer (Track 3 safeguard).

Explicitly blocks contaminated OOD datasets (SVHN overlapping MNIST 0-9,
Textures duplicating DTD, Places duplicating SUN397) and filters any residual
exact-string or high-cosine CLIP semantic overlap before OOD evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F


Tensor = torch.Tensor

BANNED_OOD_DATASETS_FOR_XTAIL10 = frozenset(
    {
        "svhn",
        "textures",
        "dtd",
        "places",
        "places365",
        "cifar100",
        "cifar-100",
        "mnist",
        "fgvcaircraft",
        "aircraft",
        "caltech101",
        "eurosat",
        "flowers102",
        "food101",
        "oxfordpets",
        "pets",
        "stanfordcars",
        "cars",
        "sun397",
    }
)


def normalize_class_label(name: str) -> str:
    """Canonicalize class strings for exact semantic collision checks."""

    text = name.lower().strip()
    text = re.sub(r"[_\-/]+", " ", text)
    text = re.sub(r"[^a-z0-9\s]", "", text)
    tokens = [t for t in text.split() if t not in ("a", "an", "the", "of")]
    # Light singularization for plural collisions (e.g. airplanes vs airplane)
    norm_tokens = [t[:-1] if len(t) > 3 and t.endswith("s") and not t.endswith("ss") else t for t in tokens]
    return " ".join(norm_tokens)


@dataclass(frozen=True)
class VocabAuditReport:
    ood_dataset: str
    kept_indices: Tuple[int, ...]
    dropped_indices: Tuple[int, ...]
    dropped_reasons: Dict[str, str]
    max_kept_text_cosine: Optional[float]


def assert_ood_dataset_allowed(ood_dataset_name: str) -> None:
    """Raise ValueError if an OOD dataset is on the X-TAIL-10 contamination banlist."""

    key = re.sub(r"[^a-z0-9\-]", "", ood_dataset_name.lower())
    if key in BANNED_OOD_DATASETS_FOR_XTAIL10:
        raise ValueError(
            f"OOD dataset '{ood_dataset_name}' is banned for X-TAIL-10 Track 3 due to "
            "known label/domain contamination (e.g., SVHN overlaps MNIST 0-9; "
            "Textures duplicates DTD; Places duplicates SUN397)."
        )


def sanitize_ood_vocabulary(
    ood_dataset_name: str,
    id_class_names: Sequence[str],
    ood_class_names: Sequence[str],
    *,
    id_text_features: Optional[Tensor] = None,
    ood_text_features: Optional[Tensor] = None,
    cosine_threshold: float = 0.92,
) -> VocabAuditReport:
    """Drop any OOD class overlapping X-TAIL ID vocabulary by string or CLIP cosine."""

    assert_ood_dataset_allowed(ood_dataset_name)
    id_norm_map = {normalize_class_label(c): c for c in id_class_names}

    sim_matrix: Optional[Tensor] = None
    if id_text_features is not None and ood_text_features is not None:
        id_w = F.normalize(id_text_features.detach().float(), dim=-1)
        ood_w = F.normalize(ood_text_features.detach().float(), dim=-1)
        sim_matrix = ood_w @ id_w.T  # [C_ood, C_id]

    kept: List[int] = []
    dropped: List[int] = []
    reasons: Dict[str, str] = {}
    max_kept_sim: Optional[float] = None

    for idx, raw_name in enumerate(ood_class_names):
        norm = normalize_class_label(raw_name)
        if norm in id_norm_map:
            dropped.append(idx)
            reasons[raw_name] = f"exact_normalized_match:{id_norm_map[norm]}"
            continue
        if sim_matrix is not None:
            max_sim_val, max_id_idx = sim_matrix[idx].max(dim=0)
            sim_f = float(max_sim_val.item())
            if sim_f >= cosine_threshold:
                dropped.append(idx)
                reasons[raw_name] = (
                    f"clip_text_cosine={sim_f:.3f}>={cosine_threshold}:"
                    f"{id_class_names[int(max_id_idx.item())]}"
                )
                continue
            max_kept_sim = sim_f if max_kept_sim is None else max(max_kept_sim, sim_f)
        kept.append(idx)

    return VocabAuditReport(
        ood_dataset=ood_dataset_name,
        kept_indices=tuple(kept),
        dropped_indices=tuple(dropped),
        dropped_reasons=reasons,
        max_kept_text_cosine=max_kept_sim,
    )
