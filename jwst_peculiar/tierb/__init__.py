"""This package provides Tier B native multi-band JWST anomaly discovery modules."""

from __future__ import annotations

__all__ = [
    "BAND_REGISTRY",
    "BandSpec",
    "SplitManifest",
    "calibrate_sky_noise",
    "canonical_surface_brightness",
    "constrained_dedup",
    "pack_sanitized_pair",
    "resample_affine_area",
    "unpack_sanitized_pair",
]

from jwst_peculiar.tierb.harmonize import (
    BAND_REGISTRY,
    BandSpec,
    SplitManifest,
    calibrate_sky_noise,
    canonical_surface_brightness,
    constrained_dedup,
    pack_sanitized_pair,
    resample_affine_area,
    unpack_sanitized_pair,
)
