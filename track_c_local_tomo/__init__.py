"""Track C: Local tomography via sinogram truncation as operator inexactness."""

from track_c_local_tomo.truncation import (
    build_local_operator,
    estimate_eta_trunc,
    make_detector_mask,
    make_roi_mask,
    run_local_tomo_resesop,
    truncate_sinogram,
)

__all__ = [
    "build_local_operator",
    "estimate_eta_trunc",
    "make_detector_mask",
    "make_roi_mask",
    "run_local_tomo_resesop",
    "truncate_sinogram",
]
