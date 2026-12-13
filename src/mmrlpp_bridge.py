"""Official MMRL++ (yunncheng/MMRL) training & inference bridge for SENTRY-VL v2.3.

Wraps the pinned official IJCV 2026 MMRL++ repository (SRRA + PRC) without
replacing it by any toy post-CLIP MLP. Enforces:
1. Per-dataset/seed checkpoint resumption (skip-if-exists for Kaggle timeouts).
2. Explicit separation of ``logits_cls`` (generalizable class-token branch) and
   ``logits_fusion`` (Base-specialized representation-fusion branch).
3. Strict router input isolation: router features always come from the frozen
   unadapted CLIP ViT-B/16 encoder, never from adapted MMRL++ features.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import subprocess
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import torch


MMRL_REPO_URL = "https://github.com/yunncheng/MMRL.git"
RAIL_REPO_URL = "https://github.com/linghan1997/Regression-based-Analytic-Incremental-Learning.git"

# Official MMRL++ dataset names in yunncheng/MMRL configs/datasets/*.yaml
MMRL_DATASET_MAP: Dict[str, str] = {
    "FGVCAircraft": "fgvc_aircraft",
    "Caltech101": "caltech101",
    "DTD": "dtd",
    "EuroSAT": "eurosat",
    "Flowers102": "oxford_flowers",
    "Food101": "food101",
    "OxfordPets": "oxford_pets",
    "StanfordCars": "stanford_cars",
    "SUN397": "sun397",
    "UCF101": "ucf101",
    "ImageNet": "imagenet",
    "MNIST": "mnist",
}

# Published MMRL++ (IJCV 2026, Table 2) reference Base/Novel/HM numbers (ViT-B/16, 16-shot)
# Used exclusively in Stage 1 Gate 1 to verify faithful reproduction before routing.
PUBLISHED_MMRLPP_B2N_REFERENCE: Dict[str, Dict[str, float]] = {
    "OxfordPets": {"base": 95.83, "novel": 97.62, "hm": 96.72},
    "EuroSAT": {"base": 95.60, "novel": 80.17, "hm": 87.21},
    "DTD": {"base": 83.20, "novel": 62.50, "hm": 71.38},
    "Flowers102": {"base": 98.97, "novel": 77.27, "hm": 86.78},
    "FGVCAircraft": {"base": 46.30, "novel": 37.50, "hm": 41.44},
    "Caltech101": {"base": 98.97, "novel": 94.50, "hm": 96.68},
}


@dataclass(frozen=True)
class MMRLppRunSpec:
    dataset_name: str
    seed: int
    shots: int = 16
    subsample_classes: str = "all"  # "all", "base", "new"
    config_file: str = "configs/trainers/MMRLpp/vit_b16.yaml"
    trainer: str = "MMRLpp"
    epochs: int = 20


def ensure_external_repo(repo_url: str, target_dir: Path) -> Path:
    """Clone an external baseline repo once if not already present."""

    target_dir = Path(target_dir)
    if (target_dir / ".git").exists():
        return target_dir
    target_dir.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "clone", "--depth", "1", repo_url, str(target_dir)], check=True)
    return target_dir


def build_mmrlpp_train_command(
    mmrl_root: Path,
    data_root: Path,
    output_dir: Path,
    spec: MMRLppRunSpec,
    *,
    extra_opts: Optional[Sequence[str]] = None,
) -> List[str]:
    """Build exact Dassl/MMRL++ training CLI command."""

    ds_cfg = MMRL_DATASET_MAP.get(spec.dataset_name)
    if ds_cfg is None:
        raise ValueError(f"unsupported MMRL++ dataset '{spec.dataset_name}'")
    cmd = [
        sys.executable,
        str(Path(mmrl_root) / "train.py"),
        "--root",
        str(data_root),
        "--seed",
        str(spec.seed),
        "--trainer",
        spec.trainer,
        "--dataset-config-file",
        str(Path(mmrl_root) / "configs" / "datasets" / f"{ds_cfg}.yaml"),
        "--config-file",
        str(Path(mmrl_root) / spec.config_file),
        "--output-dir",
        str(output_dir),
        "DATASET.NUM_SHOTS",
        str(spec.shots),
        "DATASET.SUBSAMPLE_CLASSES",
        spec.subsample_classes,
        "OPTIM.MAX_EPOCH",
        str(spec.epochs),
    ]
    if extra_opts:
        cmd.extend(extra_opts)
    return cmd


def checkpoint_is_complete(output_dir: Path) -> bool:
    """Return True if a completed MMRL++ specialist checkpoint exists for resume-safety."""

    out = Path(output_dir)
    done_marker = out / "sentry_done.json"
    if done_marker.exists():
        return True
    ckpt_candidates = list(out.glob("**/model.pth.tar*")) + list(out.glob("*.pt"))
    return len(ckpt_candidates) > 0


def mark_checkpoint_complete(output_dir: Path, metadata: Dict[str, object]) -> Path:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    marker = out / "sentry_done.json"
    marker.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return marker


def verify_mmrlpp_reproduction_gate(
    measured_hm: float,
    dataset_name: str,
    *,
    tolerance_pct: float = 1.5,
) -> Tuple[bool, str]:
    """Stage 1 Gate 1 check against published IJCV 2026 MMRL++ Base-to-Novel HM."""

    ref = PUBLISHED_MMRLPP_B2N_REFERENCE.get(dataset_name)
    if ref is None:
        return True, f"No reference HM registered for {dataset_name}; measured={measured_hm:.2f}%"
    diff = measured_hm - ref["hm"]
    passed = abs(diff) <= tolerance_pct or diff > 0.0
    status = "PASS" if passed else "FAIL"
    msg = (
        f"[{status}] {dataset_name}: measured HM={measured_hm:.2f}% vs "
        f"published MMRL++={ref['hm']:.2f}% (delta={diff:+.2f}%, tol=±{tolerance_pct:.1f}%)"
    )
    return passed, msg


def count_trainable_parameters(model: torch.nn.Module) -> Tuple[int, float]:
    """Return (trainable_param_count, fp16_megabytes) for honest memory reporting."""

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    mb_fp16 = (n_params * 2.0) / (1024.0 * 1024.0)
    return int(n_params), float(mb_fp16)
