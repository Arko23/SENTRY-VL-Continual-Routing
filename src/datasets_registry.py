"""Canonical X-TAIL-10, G-B2N, and Clean OOD dataset registry & Kaggle disk guards.

Handles:
1. Official X-TAIL-10 dataset roster + 4 canonical task orders.
2. Deduplicated global union vocabulary mapping (aligned with official RAIL).
3. Canonical prompt templates per domain.
4. Broken torchvision StanfordCars workaround via HuggingFace ``tanganke/stanford_cars``
   or mounted Kaggle input ``/kaggle/input/stanford-cars-dataset``.
5. Stream-one-at-a-time ``/tmp/datasets`` cleanup guard to respect Kaggle's 20 GB
   ``/kaggle/working`` limit (critical for ~37 GB uncompressed SUN397).
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import shutil
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import torch

from .vocab_filter import assert_ood_dataset_allowed, normalize_class_label


XTAIL10_DATASETS: Tuple[str, ...] = (
    "FGVCAircraft",
    "Caltech101",
    "DTD",
    "EuroSAT",
    "Flowers102",
    "Food101",
    "MNIST",
    "OxfordPets",
    "StanfordCars",
    "SUN397",
)

XTAIL10_ORDERS: Dict[str, Tuple[str, ...]] = {
    "Order-I_Alpha": (
        "FGVCAircraft",
        "Caltech101",
        "DTD",
        "EuroSAT",
        "Flowers102",
        "Food101",
        "MNIST",
        "OxfordPets",
        "StanfordCars",
        "SUN397",
    ),
    "Order-II_Reverse": (
        "SUN397",
        "StanfordCars",
        "OxfordPets",
        "MNIST",
        "Food101",
        "Flowers102",
        "EuroSAT",
        "DTD",
        "Caltech101",
        "FGVCAircraft",
    ),
    "Order-III_FineGrainedFirst": (
        "FGVCAircraft",
        "StanfordCars",
        "Flowers102",
        "OxfordPets",
        "Food101",
        "DTD",
        "SUN397",
        "Caltech101",
        "EuroSAT",
        "MNIST",
    ),
    "Order-IV_RandomFixed": (
        "EuroSAT",
        "OxfordPets",
        "SUN397",
        "MNIST",
        "FGVCAircraft",
        "Caltech101",
        "StanfordCars",
        "DTD",
        "Flowers102",
        "Food101",
    ),
}

GB2N_CORE_DATASETS: Tuple[str, ...] = (
    "OxfordPets",
    "Flowers102",
    "EuroSAT",
    "DTD",
    "FGVCAircraft",
    "Caltech101",
)

CLEAN_OOD_REGISTRY: Dict[str, Dict[str, str]] = {
    "KMNIST": {"tier": "far", "source": "torchvision"},
    "EMNIST-Letters": {"tier": "far", "source": "torchvision"},
    "FashionMNIST": {"tier": "far", "source": "torchvision"},
    "GTSRB": {"tier": "near", "source": "torchvision"},
    "NINCO": {
        "tier": "near",
        "source": "zenodo_or_hf",
        "zenodo_url": "https://zenodo.org/record/8013288/files/NINCO_all.tar.gz?download=1",
        "hf_id": "Rxzh/NINCO",
    },
}

DOMAIN_PROMPT_TEMPLATES: Dict[str, Tuple[str, ...]] = {
    "FGVCAircraft": ("a photo of a {}, a type of aircraft.",),
    "Caltech101": ("a photo of a {}.",),
    "DTD": ("{} texture.",),
    "EuroSAT": ("a centered satellite photo of {}.",),
    "Flowers102": ("a photo of a {}, a type of flower.",),
    "Food101": ("a photo of {}, a type of food.",),
    "MNIST": ("a photo of the number: \"{}\".",),
    "OxfordPets": ("a photo of a {}, a type of pet.",),
    "StanfordCars": ("a photo of a {}.",),
    "SUN397": ("a photo of a {}.",),
    "GTSRB": ("a zoomed in photo of a \"{}\" traffic sign.",),
    "KMNIST": ("a handwritten Japanese character {}.",),
    "EMNIST-Letters": ("a handwritten letter {}.",),
    "FashionMNIST": ("a photo of a {}.",),
    "NINCO": ("a photo of a {}.",),
}

STANFORD_CARS_HF_ID = "tanganke/stanford_cars"
STANFORD_CARS_KAGGLE_FALLBACK = Path("/kaggle/input/stanford-cars-dataset")

FLOWERS102_CLASSES: Tuple[str, ...] = (
    "pink primrose", "hard-leaved pocket orchid", "canterbury bells", "sweet pea", "english marigold",
    "tiger lily", "moon orchid", "bird of paradise", "monkshood", "globe thistle", "snapdragon",
    "colt's foot", "king protea", "spear thistle", "yellow iris", "globe-flower", "purple coneflower",
    "peruvian lily", "balloon flower", "giant white arum lily", "fire lily", "pincushion flower",
    "fritillary", "red ginger", "grape hyacinth", "corn poppy", "prince of wales feathers",
    "stemless gentian", "artichoke", "sweet william", "carnation", "garden phlox", "love in the mist",
    "mexican aster", "alpine sea holly", "ruby-lipped cattleya", "cape flower", "great masterwort",
    "siam tulip", "lenten rose", "barbeton daisy", "daffodil", "sword lily", "poinsettia",
    "bolero deep blue", "wallflower", "marigold", "buttercup", "oxeye daisy", "common dandelion",
    "petunia", "wild pansy", "primula", "sunflower", "pelargonium", "bishop of llandaff", "gaura",
    "geranium", "orange dahlia", "pink-yellow dahlia", "cautleya spicata", "japanese anemone",
    "black-eyed susan", "silverbush", "californian poppy", "osteospermum", "spring crocus",
    "bearded iris", "windflower", "tree poppy", "gazania", "azalea", "water lily", "rose",
    "thorn apple", "morning glory", "passion flower", "lotus", "toad lily", "anthurium",
    "frangipani", "clematis", "hibiscus", "columbine", "desert-rose", "tree mallow", "magnolia",
    "cyclamen", "watercress", "canna lily", "hippeastrum", "bee balm", "ball moss", "foxglove",
    "bougainvillea", "camellia", "mallow", "mexican petunia", "bromelia", "blanket flower",
    "trumpet creeper", "blackberry lily",
)

GTSRB_CLASSES: Tuple[str, ...] = (
    "speed limit 20 km/h", "speed limit 30 km/h", "speed limit 50 km/h", "speed limit 60 km/h",
    "speed limit 70 km/h", "speed limit 80 km/h", "end of speed limit 80 km/h", "speed limit 100 km/h",
    "speed limit 120 km/h", "no passing", "no passing for trucks over 3.5 tons",
    "right-of-way at next intersection", "priority road", "yield", "stop", "no vehicles",
    "trucks over 3.5 tons prohibited", "no entry", "general caution", "dangerous curve left",
    "dangerous curve right", "double curve", "bumpy road", "slippery road", "road narrows on right",
    "road work", "traffic signals", "pedestrians", "children crossing", "bicycles crossing",
    "beware of ice/snow", "wild animals crossing", "end of all speed and passing limits",
    "turn right ahead", "turn left ahead", "ahead only", "go straight or right",
    "go straight or left", "keep right", "keep left", "roundabout mandatory",
    "end of no passing", "end of no passing by trucks over 3.5 tons",
)


@dataclass(frozen=True)
class UnionVocabulary:
    """Deduplicated global union class vocabulary across X-TAIL-10."""

    global_class_names: Tuple[str, ...]
    global_prompts: Tuple[str, ...]
    local_to_global: Dict[str, torch.Tensor]
    collisions: Dict[str, List[str]]


def build_union_vocabulary(
    domain_class_names: Mapping[str, Sequence[str]],
    *,
    dataset_order: Sequence[str] = XTAIL10_DATASETS,
) -> UnionVocabulary:
    """Build deterministic deduplicated union class map across sequential domains."""

    norm_to_gid: Dict[str, int] = {}
    global_names: List[str] = []
    global_prompts: List[str] = []
    local_to_global: Dict[str, torch.Tensor] = {}
    collisions: Dict[str, List[str]] = {}

    for ds_name in dataset_order:
        if ds_name not in domain_class_names:
            continue
        template = DOMAIN_PROMPT_TEMPLATES.get(ds_name, ("a photo of a {}.",))[0]
        local_ids: List[int] = []
        for cls_name in domain_class_names[ds_name]:
            norm = normalize_class_label(cls_name)
            if norm in norm_to_gid:
                gid = norm_to_gid[norm]
                collisions.setdefault(norm, [global_names[gid]]).append(f"{ds_name}:{cls_name}")
            else:
                gid = len(global_names)
                norm_to_gid[norm] = gid
                global_names.append(cls_name)
                global_prompts.append(template.format(cls_name))
            local_ids.append(gid)
        local_to_global[ds_name] = torch.tensor(local_ids, dtype=torch.long)

    return UnionVocabulary(
        global_class_names=tuple(global_names),
        global_prompts=tuple(global_prompts),
        local_to_global=local_to_global,
        collisions=collisions,
    )


def sample_few_shot_indices(
    labels: Sequence[int],
    *,
    shots_per_class: int = 16,
    seed: int = 1,
) -> List[int]:
    """Deterministically sample class-balanced K-shot indices from a training split."""

    import random

    rng = random.Random(seed)
    by_class: Dict[int, List[int]] = {}
    for idx, lbl in enumerate(labels):
        by_class.setdefault(int(lbl), []).append(idx)

    selected: List[int] = []
    for cls_id in sorted(by_class.keys()):
        pool = list(by_class[cls_id])
        rng.shuffle(pool)
        if len(pool) < shots_per_class:
            raise ValueError(
                f"class {cls_id} has only {len(pool)} samples; cannot sample {shots_per_class}-shot"
            )
        selected.extend(pool[:shots_per_class])
    return sorted(selected)


def split_base_novel_classes(
    num_classes: int,
    *,
    base_ratio: float = 0.5,
) -> Tuple[List[int], List[int]]:
    """Deterministic CoOp/MMRL++ first-half Base, second-half Novel class split.

    Official CoOp/MaPLe/MMRL++ splits classes in sorted order: first half = Base,
    second half = Novel (ceil(C/2) base classes for odd C).
    """

    if num_classes < 2:
        raise ValueError("num_classes must be at least 2")
    n_base = int(round(num_classes * base_ratio))
    n_base = max(1, min(num_classes - 1, n_base))
    base_ids = list(range(n_base))
    novel_ids = list(range(n_base, num_classes))
    return base_ids, novel_ids


def cleanup_scratch_dataset(dataset_dir: Path, *, min_free_gb: float = 8.0) -> bool:
    """Delete ephemeral ``/tmp/datasets/<name>`` directory after caching features.

    Protects Kaggle sessions from disk exhaustion (especially 37 GB SUN397).
    """

    path = Path(dataset_dir)
    if not path.exists():
        return False
    # Safety guard: only auto-delete inside /tmp
    if not str(path.resolve()).startswith("/tmp/"):
        raise ValueError(f"refusing to auto-delete outside /tmp: {path}")
    usage = shutil.disk_usage(path.parent)
    free_gb = usage.free / (1024.0 ** 3)
    shutil.rmtree(path, ignore_errors=True)
    return free_gb < min_free_gb


def save_split_manifest(
    manifest_path: Path,
    *,
    dataset: str,
    seed: int,
    shots: int,
    train_indices: Sequence[int],
    base_ids: Optional[Sequence[int]] = None,
    novel_ids: Optional[Sequence[int]] = None,
) -> Path:
    """Persist immutable split manifest for exact reproducibility."""

    payload = {
        "dataset": dataset,
        "seed": int(seed),
        "shots": int(shots),
        "train_indices": [int(i) for i in train_indices],
        "base_ids": [int(i) for i in base_ids] if base_ids is not None else None,
        "novel_ids": [int(i) for i in novel_ids] if novel_ids is not None else None,
    }
    manifest_path = Path(manifest_path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return manifest_path


def validate_clean_ood_roster(ood_names: Sequence[str]) -> None:
    """Enforce Track 3 banlist across all configured OOD evaluation datasets."""

    for name in ood_names:
        assert_ood_dataset_allowed(name)
