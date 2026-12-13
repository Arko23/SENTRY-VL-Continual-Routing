#!/usr/bin/env python3
"""Refresh the embedded standalone SENTRY-VL v2.5 bundle across notebooks/01..04.

Allows every notebook in ``notebooks/`` to run 1-click on Google Colab, Kaggle,
or a local Jupyter server with bit-exact ``src/``, ``configs/``, and ``tests/``.
"""

from __future__ import annotations

import ast
import base64
import hashlib
import io
import tarfile
from pathlib import Path

import nbformat as nbf

REPO_ROOT = Path(__file__).resolve().parent.parent

INCLUDE_GLOBS = (
    "pyproject.toml",
    "configs/*.yaml",
    "src/__init__.py",
    "src/selective_routing.py",
    "src/lco_b2n_gate.py",
    "src/open_world_safety.py",
    "src/rail_baseline.py",
    "src/mmrlpp_bridge.py",
    "src/mmrlpp_runner.py",
    "src/xtail_eval.py",
    "src/stage4_eval.py",
    "src/datasets_registry.py",
    "src/vocab_filter.py",
    "src/metrics.py",
    "src/plotting.py",
    "tests/*.py",
)

NOTEBOOK_FILES = (
    "01_stage1_env_and_mmrlpp_verify.ipynb",
    "02_stage2_clip_cache_and_gates.ipynb",
    "03_stage3_xtail10_v25.ipynb",
    "04_stage4_gb2n_ood_v25.ipynb",
)


def build_tar_b64() -> tuple[str, str]:
    buf = io.BytesIO()
    manifest_parts = []
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        files = sorted(
            {p for pattern in INCLUDE_GLOBS for p in REPO_ROOT.glob(pattern) if p.is_file()}
        )
        for fpath in files:
            arcname = fpath.relative_to(REPO_ROOT).as_posix()
            tf.add(fpath, arcname=arcname)
            h = hashlib.sha256(fpath.read_bytes()).hexdigest()
            manifest_parts.append(f"{arcname}:{h}")
    payload_sha = hashlib.sha256("\n".join(manifest_parts).encode("utf-8")).hexdigest()[:16]
    return base64.b64encode(buf.getvalue()).decode("ascii"), payload_sha


def make_setup_cell(b64_payload: str, payload_sha: str) -> str:
    return f"""import base64, io, json, os, shutil, subprocess, sys, tarfile, time
from pathlib import Path
import torch

IN_COLAB = ('google.colab' in sys.modules) or (Path('/content').exists() and not Path('/kaggle').exists())
IN_KAGGLE = Path('/kaggle/working').exists()

if IN_COLAB:
    from google.colab import drive
    drive.mount('/content/drive', force_remount=False)
    WORK_DIR = Path('/content/drive/MyDrive/SENTRY_VL_v25')
    SCRATCH_DATA = Path('/content/tmp_datasets')
    REPO_DIR = Path('/content/SENTRY_VL_v25_repo')
elif IN_KAGGLE:
    WORK_DIR = Path('/kaggle/working/SENTRY_VL_v25')
    SCRATCH_DATA = Path('/tmp/datasets')
    REPO_DIR = Path('/kaggle/working/SENTRY_VL_v25_repo')
else:
    WORK_DIR = Path('.').resolve() / 'work_v25'
    SCRATCH_DATA = Path('/tmp/datasets')
    REPO_DIR = Path('.').resolve()
    if not (REPO_DIR / 'src' / 'selective_routing.py').exists() and (REPO_DIR.parent / 'src' / 'selective_routing.py').exists():
        REPO_DIR = REPO_DIR.parent

CACHE_DIR = WORK_DIR / 'sentry_cache'
CKPT_DIR = WORK_DIR / 'checkpoints'
RESULTS_DIR = WORK_DIR / 'results'
EXTERNAL_DIR = Path('/content/external' if IN_COLAB else (WORK_DIR / 'external'))
for d in (WORK_DIR, SCRATCH_DATA, CACHE_DIR, CKPT_DIR, RESULTS_DIR, EXTERNAL_DIR, REPO_DIR):
    d.mkdir(parents=True, exist_ok=True)

# 100% Standalone Auto-Unpack: SENTRY-VL v2.5 verified bundle (sha={payload_sha})
_EMBEDDED_SENTRY_V25_BUNDLE_B64 = {b64_payload!r}

if IN_COLAB or IN_KAGGLE or not (REPO_DIR / 'src' / 'selective_routing.py').exists():
    with tarfile.open(fileobj=io.BytesIO(base64.b64decode(_EMBEDDED_SENTRY_V25_BUNDLE_B64)), mode='r:gz') as _tf:
        _tf.extractall(path=REPO_DIR)
    print(f'[STANDALONE v2.5] Unpacked verified SENTRY-VL v2.5 package (sha={payload_sha}) into {{REPO_DIR}}')

if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
env_name = 'Google Colab' if IN_COLAB else ('Kaggle' if IN_KAGGLE else 'Local')
print(f'Env: {{env_name}} | Device: {{device}} | Repo: {{REPO_DIR}} | Work: {{WORK_DIR}}')
if torch.cuda.is_available():
    print('GPU:', torch.cuda.get_device_name(0))
"""


def main() -> None:
    b64, sha = build_tar_b64()
    print(f"Embedded SENTRY-VL v2.5 payload: {len(b64) / 1024:.1f} KB (sha={sha})")
    setup_src = make_setup_cell(b64, sha)
    nb_dir = REPO_ROOT / "notebooks"

    for name in NOTEBOOK_FILES:
        nb_path = nb_dir / name
        if not nb_path.exists():
            raise FileNotFoundError(f"Missing notebook: {nb_path}")
        nb = nbf.read(nb_path, as_version=4)
        nb["cells"][1]["source"] = setup_src
        # Strip execution outputs & counts for clean git diffs
        for cell in nb["cells"]:
            if cell["cell_type"] == "code":
                cell["outputs"] = []
                cell["execution_count"] = None
        nb["metadata"]["kernelspec"] = {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        }
        nbf.write(nb, nb_path)
        loaded = nbf.read(nb_path, as_version=4)
        nbf.validate(loaded)
        for ci, cell in enumerate(loaded["cells"]):
            if cell["cell_type"] == "code":
                ast.parse(cell["source"], filename=f"{name}:cell_{ci}")
        print(f"[SYNCED OK] notebooks/{name} ({nb_path.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
