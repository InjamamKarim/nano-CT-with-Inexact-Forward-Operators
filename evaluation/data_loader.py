"""Data loading helpers matching the cond-inn4nanoct split and file layout."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

DEFAULT_NUM_SAMPLES = 32095

# Maps human-readable method names to (kind, path-key) tuples.
NON_LEARNED_MAP: Dict[str, str] = {
    "FBP": "fbp",
    "Dremel": "dremel",
    "RESESOP": "resesop",
    "RESESOP-0.8": "resesop-0.8",
    "RESESOP-1.2": "resesop-1.2",
}

LEARNED_MAP: Dict[str, Tuple[str, str]] = {
    "UNet": ("unet", "standard"),
    "CiNN": ("cinn", "standard"),
    "CiUNet": ("iunet", "standard"),
    "CiNNRes": ("cinn", "residual"),
    "CiUNetRes": ("iunet", "residual"),
}


def get_split_slice(split: str, num_samples: int = DEFAULT_NUM_SAMPLES) -> slice:
    """Return exact train/val/test slice matching ``PhantomDataset``."""
    train_end = int(0.95 * num_samples)
    val_end = int(0.99 * num_samples)
    if split == "train":
        return slice(0, train_end)
    if split == "val":
        return slice(train_end, val_end)
    if split == "test":
        return slice(val_end, num_samples)
    if split == "all":
        return slice(0, num_samples)
    raise ValueError(f"Unknown split '{split}'. Use 'train', 'val', 'test', or 'all'.")


def load_phantoms(
    data_dir: str | Path = "data",
    split: str = "test",
    num_samples: Optional[int] = None,
) -> np.ndarray:
    """Load ground-truth phantoms from ``data/phantom/phantom.npy``."""
    path = Path(data_dir) / "phantom" / "phantom.npy"
    if not path.exists():
        raise FileNotFoundError(f"Phantom file not found: {path}")
    arr = np.load(path, mmap_mode="r")
    n = arr.shape[0] if num_samples is None else num_samples
    return np.asarray(arr[get_split_slice(split, n)])


def load_recos(
    method: str,
    split: str = "test",
    data_dir: str | Path = "data",
    models_dir: str | Path = "trained-models",
    perturbation: str = "perturbed",
    geometry: str = "parallel-beam",
    input_method: str = "resesop",
    cond_net: str = "untrained-cond-net",
    version: int = 0,
    num_samples: Optional[int] = None,
    return_std: bool = False,
):
    """Load reconstructions (and optionally std maps) for any baseline method."""
    if method in NON_LEARNED_MAP:
        file_key = NON_LEARNED_MAP[method]
        path = Path(data_dir) / "recos" / perturbation / geometry / f"{file_key}.npy"
        if not path.exists():
            raise FileNotFoundError(f"Reconstruction file not found: {path}")
        arr = np.load(path, mmap_mode="r")
        n = arr.shape[0] if num_samples is None else num_samples
        recos = np.asarray(arr[get_split_slice(split, n)])
        if return_std:
            return recos, None
        return recos

    if method in LEARNED_MAP:
        if split != "test":
            raise ValueError(
                f"Saved model predictions under '{models_dir}' only exist for split='test'."
            )
        model_folder, residual_label = LEARNED_MAP[method]
        base = (
            Path(models_dir)
            / model_folder
            / cond_net
            / residual_label
            / perturbation
            / geometry
            / input_method
            / f"version_{version}"
            / input_method
        )
        if not base.exists():
            raise FileNotFoundError(f"Model prediction directory not found: {base}")
        img_dirs = sorted(
            (p for p in base.iterdir() if p.is_dir() and p.name.startswith("images_")),
            key=lambda p: int(p.name.split("_")[-1]),
        )
        if not img_dirs:
            raise FileNotFoundError(f"No images_* directories found in: {base}")
        recos = np.asarray([np.load(d / "reco_nn.npy").squeeze() for d in img_dirs])
        if return_std:
            std_paths = [d / "std.npy" for d in img_dirs]
            if all(p.exists() for p in std_paths):
                stds = np.asarray([np.load(p).squeeze() for p in std_paths])
            else:
                stds = None
            return recos, stds
        return recos

    raise ValueError(
        f"Unknown method '{method}'. Expected one of "
        f"{list(NON_LEARNED_MAP) + list(LEARNED_MAP)}."
    )
