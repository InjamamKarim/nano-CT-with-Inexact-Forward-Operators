#!/usr/bin/env python3
"""Convert Zenodo nano-CT HDF5/PKL/NPY datasets into unified .npy arrays.

This standalone local script mirrors the layout written by
``cond-inn4nanoct/src/learned_reco/data.py`` without modifying any file inside
the cloned reference repositories.

Expected input layout:
    <parallel_path>/
        phantoms/phantom_db.h5
        sinograms/sinogram_db.h5
        results/backpropagation_<idx>[_eta_factor_<f>][_original].pkl
        results_dremel/reconstruction_<idx>[_original].npy
    <fan_path>/
        results/backpropagation_<idx>[_original].pkl
        results_dremel/reconstruction_<idx>[_original].npy

Output layout under ``--spath_out`` (default: ``data/``):
    data/phantom/phantom.npy
    data/recos/<perturbed|unperturbed>/<parallel-beam|fan-beam>/<method>.npy
"""

from __future__ import annotations

import argparse
import os
import pickle
import sys
from pathlib import Path
from typing import Iterable, List, Optional

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


ZENODO_INSTRUCTIONS = """
Dataset files were not found. Download them from Zenodo and unpack them into:
  - parallel_beam_nano_ct_dataset/experiment#1/
  - fan_beam_nano_ct_dataset/experiment#1/
References:
  - Simulated nanoCT Datasets: https://doi.org/10.5281/zenodo.8123498
  - Supplementary Material Part I (Dremel, RESESOP, trained models):
      https://doi.org/10.5281/zenodo.8283660
  - Supplementary Material Part II (RESESOP eta=0.8/1.2):
      https://doi.org/10.5281/zenodo.8283697
""".strip()


def _require_h5py():
    try:
        import h5py  # type: ignore
    except ImportError as exc:
        raise ImportError(
            "h5py is required to read phantom_db.h5 and sinogram_db.h5."
        ) from exc
    return h5py


def _pad_if_needed(arr: np.ndarray, pad: bool) -> np.ndarray:
    if not pad:
        return arr
    padded = np.pad(arr, ((0, 0), (0, 1), (0, 1)), mode="constant", constant_values=0)
    return padded.astype(np.float32)


def _index_map(h5_file) -> List[Optional[int]]:
    raw_ids = h5_file["id"]["data"][:]
    ids: List[Optional[int]] = [None] * len(raw_ids)
    for pos, sample_id in enumerate(raw_ids):
        ids[int(sample_id)] = pos
    return ids


def load_phantoms(spath: Path, idxs: Iterable[int], pad: bool = False) -> np.ndarray:
    h5py = _require_h5py()
    h5_path = spath / "phantoms" / "phantom_db.h5"
    with h5py.File(h5_path, "r") as f:
        ids = _index_map(f)
        out = [f["phantoms"]["original"][ids[i]] for i in idxs]
    return _pad_if_needed(np.asarray(out), pad)


def load_sinograms(
    spath: Path, idxs: Iterable[int], perturbed: bool
) -> np.ndarray:
    h5py = _require_h5py()
    h5_path = spath / "sinograms" / "sinogram_db.h5"
    key = "perturbed" if perturbed else "original"
    with h5py.File(h5_path, "r") as f:
        ids = _index_map(f)
        out = [f["sinograms"][key][ids[i]] for i in idxs]
    return np.asarray(out)


def compute_fbp_parallel(
    sinograms: np.ndarray,
    im_shape: tuple[int, int] = (255, 255),
    num_angles: int = 567,
    pad: bool = False,
) -> np.ndarray:
    """Compute parallel-beam FBP using ODL if installed, else scikit-image."""
    try:
        import odl  # type: ignore

        det_shape = sinograms.shape[1]
        space = odl.uniform_discr(
            min_pt=[-im_shape[0] / 2, -im_shape[1] / 2],
            max_pt=[im_shape[0] / 2, im_shape[1] / 2],
            shape=im_shape,
            dtype="float32",
        )
        angle_part = odl.uniform_partition(0, np.pi, num_angles)
        det_part = odl.uniform_partition(-det_shape / 2, det_shape / 2, det_shape)
        geom = odl.tomo.Parallel2dGeometry(angle_part, det_part)
        ray_trafo = odl.tomo.RayTransform(space, geom)
        fbp_op = odl.tomo.fbp_op(ray_trafo)
        fbp = np.asarray([np.asarray(fbp_op(s.T)) for s in sinograms])
    except ImportError:
        from skimage.transform import iradon

        phi_step = 180.0 / num_angles
        theta = np.linspace(0.5 * phi_step, 180.0 - 0.5 * phi_step, num_angles)
        fbp = np.asarray(
            [
                iradon(s, theta=theta, output_size=im_shape[0], circle=True)
                for s in sinograms
            ]
        )
    return _pad_if_needed(fbp.astype(np.float32), pad)


def load_dremel_recos(
    spath: Path, idxs: Iterable[int], perturbed: bool, pad: bool = False
) -> np.ndarray:
    suffix = "" if perturbed else "_original"
    out = [
        np.load(spath / "results_dremel" / f"reconstruction_{i}{suffix}.npy")
        for i in idxs
    ]
    return _pad_if_needed(np.asarray(out), pad)


def load_resesop_recos(
    spath: Path,
    idxs: Iterable[int],
    perturbed: bool,
    eta_fac: Optional[float] = None,
    pad: bool = False,
) -> np.ndarray:
    eta_suffix = f"_eta_factor_{eta_fac}" if eta_fac is not None else ""
    orig_suffix = "" if perturbed else "_original"
    out = []
    for i in idxs:
        pkl_path = spath / "results" / f"backpropagation_{i}{eta_suffix}{orig_suffix}.pkl"
        with open(pkl_path, "rb") as f:
            out.append(pickle.load(f))
    return _pad_if_needed(np.asarray(out), pad)


def save_npy(path: Path, array: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, array)
    print(f"Saved {path} with shape {array.shape} dtype={array.dtype}")


def check_dataset_presence(parallel_path: Path, fan_path: Path) -> bool:
    required = [
        parallel_path / "phantoms" / "phantom_db.h5",
        parallel_path / "sinograms" / "sinogram_db.h5",
    ]
    missing = [p for p in required if not p.exists()]
    if missing:
        print("Missing required dataset files:")
        for p in missing:
            print(f"  - {p}")
        print()
        print(ZENODO_INSTRUCTIONS)
        return False
    return True


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Convert nano-CT HDF5/PKL/NPY dataset files into unified .npy arrays."
    )
    parser.add_argument(
        "--parallel_path",
        type=Path,
        default=PROJECT_ROOT / "parallel_beam_nano_ct_dataset" / "experiment#1",
    )
    parser.add_argument(
        "--fan_path",
        type=Path,
        default=PROJECT_ROOT / "fan_beam_nano_ct_dataset" / "experiment#1",
    )
    parser.add_argument(
        "--spath_out",
        type=Path,
        default=PROJECT_ROOT / "data",
    )
    parser.add_argument("--num_samples", type=int, default=32095)
    parser.add_argument("--pad", action="store_true", help="Zero-pad 255x255 to 256x256.")
    parser.add_argument("--dry_run", action="store_true", help="Only check input availability.")
    args = parser.parse_args()

    if not check_dataset_presence(args.parallel_path, args.fan_path):
        return 1
    if args.dry_run:
        print("Required HDF5 files are present. Ready to convert.")
        return 0

    idxs = list(range(args.num_samples))
    out = args.spath_out

    save_npy(out / "phantom" / "phantom.npy", load_phantoms(args.parallel_path, idxs, pad=args.pad))

    for perturbed, label in ((True, "perturbed"), (False, "unperturbed")):
        sinos = load_sinograms(args.parallel_path, idxs, perturbed=perturbed)
        fbp = compute_fbp_parallel(sinos, num_angles=sinos.shape[0] if sinos.ndim == 2 else sinos.shape[-1], pad=args.pad)
        save_npy(out / "recos" / label / "parallel-beam" / "fbp.npy", fbp)

    optional_jobs = [
        ("parallel-beam", args.parallel_path, "dremel", lambda: load_dremel_recos(args.parallel_path, idxs, True, args.pad)),
        ("fan-beam", args.fan_path, "dremel", lambda: load_dremel_recos(args.fan_path, idxs, True, args.pad)),
        ("parallel-beam", args.parallel_path, "resesop", lambda: load_resesop_recos(args.parallel_path, idxs, True, None, args.pad)),
        ("fan-beam", args.fan_path, "resesop", lambda: load_resesop_recos(args.fan_path, idxs, True, None, args.pad)),
        ("parallel-beam", args.parallel_path, "resesop-0.8", lambda: load_resesop_recos(args.parallel_path, idxs, True, 0.8, args.pad)),
        ("parallel-beam", args.parallel_path, "resesop-1.2", lambda: load_resesop_recos(args.parallel_path, idxs, True, 1.2, args.pad)),
    ]
    for geom, _, name, loader in optional_jobs:
        try:
            save_npy(out / "recos" / "perturbed" / geom / f"{name}.npy", loader())
        except FileNotFoundError as exc:
            print(f"Skipping {geom}/{name}: missing file ({exc.filename})")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
