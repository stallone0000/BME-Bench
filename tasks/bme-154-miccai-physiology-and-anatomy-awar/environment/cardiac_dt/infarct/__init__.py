"""Anatomy-aware ischemic infarct core and morphological border-zone synthesis."""

from cardiac_dt.infarct.scar_synthesis import (
    AHA_CORONARY_TERRITORIES,
    build_border_zone_halo,
    generate_ischemic_scar_mask,
)

__all__ = [
    "AHA_CORONARY_TERRITORIES",
    "build_border_zone_halo",
    "generate_ischemic_scar_mask",
]
