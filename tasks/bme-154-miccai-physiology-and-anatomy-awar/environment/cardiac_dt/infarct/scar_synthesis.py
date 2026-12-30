"""Anatomy-aware transmural ischemic scar synthesis and KD-tree morphological border-zone halo."""

import numpy as np
import scipy.ndimage as nd
from scipy.spatial import cKDTree

# Standard 7 clinical left-ventricular coronary-territory groupings over the 17-segment AHA model
AHA_CORONARY_TERRITORIES = {
    "A1": [7, 8, 9, 13, 14],                     # Septal
    "A2": [13, 14, 15, 16, 17],                  # Apical anteroseptal
    "A3": [1, 2, 3, 7, 8, 9, 13, 14, 15, 16, 17],  # Extensive anterior
    "A4": [1, 6, 7, 12, 13, 16, 17],             # Limited anterior
    "B1": [5, 6, 11, 12, 16],                    # Lateral
    "B2": [3, 4, 9, 10, 14, 15, 17],             # Inferior
    "B3": [3, 4, 5, 9, 10, 11, 12, 15, 16],      # Inferolateral
}


def build_border_zone_halo(xyz, tv, scar_bool, bz_radius_cm=0.85):
    """
    Construct the morphological 3-class pathology mask (0=Healthy, 1=Scar Core, 2=Border Zone)
    strictly within the left ventricle (tv < 0.5) using a Euclidean KD-tree halo around the scar core.
    """
    pts = np.asarray(xyz, dtype=np.float64)
    lv_mask = np.asarray(tv, dtype=np.float64) < 0.5
    scar_lv = np.asarray(scar_bool, dtype=bool) & lv_mask
    mask = np.zeros(pts.shape[0], dtype=np.int32)
    scar_indices = np.where(scar_lv)[0]
    if scar_indices.size == 0:
        return mask

    mask[scar_indices] = 1
    if bz_radius_cm > 0.0:
        lv_healthy_indices = np.where((mask == 0) & lv_mask)[0]
        if lv_healthy_indices.size > 0:
            tree = cKDTree(pts[scar_indices])
            dists, _ = tree.query(pts[lv_healthy_indices], k=1)
            bz_indices = lv_healthy_indices[dists <= float(bz_radius_cm)]
            mask[bz_indices] = 2
    return mask


def generate_ischemic_scar_mask(
    mesh_dict,
    target_aha_zones,
    transmural_type="transmural",
    radius_cm=2.2,
    base_threshold=0.50,
    transmural_decay=0.15,
    noise_amp=0.35,
    bz_radius_cm=0.85,
    seed=0,
):
    """
    Synthesize a spatially smooth, irregular, transmurally graded left-ventricular ischemic scar core
    and its surrounding morphological border zone (BZ):
        Scar = { x in LV | N(x) > base_threshold + transmural_decay * (1 - tm(x)) }
    with an endocardial restriction (tm > 0.45) when transmural_type == 'subendo'.
    """
    rng = np.random.default_rng(int(seed))
    pts = np.asarray(mesh_dict["xyz"], dtype=np.float64)
    tm = np.asarray(mesh_dict["tm"], dtype=np.float64)
    tv = np.asarray(mesh_dict["tv"], dtype=np.float64)
    aha = np.asarray(mesh_dict["aha"], dtype=np.int32)
    lv_mask = tv < 0.5

    # Generate smooth 3D spatially correlated random field
    mins = pts.min(axis=0) - 0.5
    maxs = pts.max(axis=0) + 0.5
    grid_n = 20
    smooth_grid = nd.gaussian_filter(rng.random((grid_n, grid_n, grid_n)), sigma=3.5)
    coords = ((pts - mins) / (maxs - mins + 1e-12) * (grid_n - 1.0)).T
    noise = nd.map_coordinates(smooth_grid, coords, order=1)
    noise = (noise - np.mean(noise)) / (np.std(noise) + 1e-8)

    roi_mask = np.isin(aha, target_aha_zones) & lv_mask
    if not np.any(roi_mask):
        return np.zeros(pts.shape[0], dtype=np.int32)
    center_xyz = np.mean(pts[roi_mask], axis=0)

    dist = np.linalg.norm(pts - center_xyz[None, :], axis=1)
    field = np.exp(-0.5 * (dist / float(radius_cm)) ** 2) + float(noise_amp) * 0.18 * noise

    dynamic_threshold = float(base_threshold) + float(transmural_decay) * (1.0 - tm)
    if transmural_type == "subendo":
        is_scar = lv_mask & (field > dynamic_threshold) & (tm > 0.45)
    else:
        is_scar = lv_mask & (field > dynamic_threshold)

    return build_border_zone_halo(pts, tv, is_scar, bz_radius_cm=bz_radius_cm)
