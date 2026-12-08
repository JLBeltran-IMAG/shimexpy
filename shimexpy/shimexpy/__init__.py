"""
ShimExPy: Spatial Harmonics Imaging for X-ray Physics in Python
===============================================================

This package provides tools for spatial harmonics X-ray imaging analysis.
"""

# Import main functionality
from .core.fourier_harmonics import (
    shi_fft,
    get_fourier_harmonics,
    get_projected_period,
)

from .core.contrast import (
    contrast_retrieval,
    get_spatial_harmonics,
    get_contrast,
    get_contrasts,
    get_all_contrasts,
    get_all_harmonic_contrasts
)

from .core.unwrapping import (
    skimage_unwrap,
    ls_unwrap
)

from .io.file_io import (
    load_image,
    save_image,
    save_block_grid,
    load_block_grid
)

from .utils.ffc import ffc, FFCQualityAssessment
from .utils.crop import crop


__all__ = [
    # Spatial Harmonics
    "shi_fft",
    "get_fourier_harmonics",
    "get_projected_period",
    "contrast_retrieval",
    "get_spatial_harmonics",
    "get_contrast",
    "get_contrasts",
    "get_all_contrasts",
    "get_all_harmonic_contrasts",

    # Unwrapping Phase
    "skimage_unwrap",
    "ls_unwrap",

    # File I/O
    "load_image",
    "save_image",
    "save_block_grid",
    "load_block_grid",

    # Utilities
    "ffc",
    "FFCQualityAssessment",
    "crop",
]

# Version information
__version__ = '0.1.0'


