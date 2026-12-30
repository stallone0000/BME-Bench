"""Anatomical and clinical metrics for 3D myocardial infarction localization and safety auditing."""

import numpy as np
from scipy.spatial import cKDTree


def compute_dice_scores(pred_labels, gt_labels):
    """Compute class-wise Dice scores for Normal (0), Scar Core (1), and Border Zone (2)."""
    pred = np.asarray(pred_labels, dtype=np.int32).reshape(-1)
    gt = np.asarray(gt_labels, dtype=np.int32).reshape(-1)
    out = {}
    for cls_id, name in ((0, "normal"), (1, "scar"), (2, "bz")):
        p = pred == cls_id
        g = gt == cls_id
        inter = int(np.sum(p & g))
        tot = int(np.sum(p) + np.sum(g))
        out[name] = 1.0 if tot == 0 else float(2.0 * inter / tot)
    return out


def evaluate_aha_localization(pred_labels, gt_labels, xyz, aha):
    """
    Compute AHA 17-segment localization score:
        0.5 * center_AHA_match + 0.2 * covered_AHA_IoU + 0.3 * (1 - norm_center_distance)
    where norm_center_distance is the Euclidean distance between predicted and true scar centroids
    normalized by the maximum pairwise LV diameter.
    """
    pred = np.asarray(pred_labels, dtype=np.int32).reshape(-1)
    gt = np.asarray(gt_labels, dtype=np.int32).reshape(-1)
    pts = np.asarray(xyz, dtype=np.float64)
    aha_arr = np.asarray(aha, dtype=np.int32).reshape(-1)

    p_scar = pred == 1
    g_scar = gt == 1
    if not np.any(g_scar):
        burden = float(np.mean(p_scar))
        return {"aha_score": 1.0 if burden <= 0.01 else 0.0, "center_distance": 0.0, "covered_iou": 1.0 if burden <= 0.01 else 0.0}
    if not np.any(p_scar):
        return {"aha_score": 0.0, "center_distance": 1.0, "covered_iou": 0.0}

    lv_pts = pts[aha_arr > 0]
    # Exact maximum pairwise LV diameter
    diff = lv_pts[:, None, :] - lv_pts[None, :, :]
    max_dist = float(np.max(np.linalg.norm(diff, axis=-1))) + 1e-12

    c_pred = np.mean(pts[p_scar], axis=0)
    c_gt = np.mean(pts[g_scar], axis=0)
    tree = cKDTree(pts)
    _, idx_pred = tree.query(c_pred)
    _, idx_gt = tree.query(c_gt)

    center_dist = min(1.0, float(np.linalg.norm(pts[idx_pred] - pts[idx_gt]) / max_dist))
    center_match = 1.0 if int(aha_arr[idx_pred]) == int(aha_arr[idx_gt]) else 0.0

    pred_aha = set(int(x) for x in np.unique(aha_arr[p_scar]) if int(x) > 0)
    gt_aha = set(int(x) for x in np.unique(aha_arr[g_scar]) if int(x) > 0)
    union = pred_aha | gt_aha
    iou = float(len(pred_aha & gt_aha) / len(union)) if union else 0.0

    score = 0.5 * center_match + 0.2 * iou + 0.3 * (1.0 - center_dist)
    return {"aha_score": float(score), "center_distance": float(center_dist), "covered_iou": float(iou)}


def compute_anatomical_penalties(pred_labels, xyz, tv, tm):
    """Compute anatomical plausibility diagnostics: RV spill rate, scar compactness, and mean transmurality."""
    pred = np.asarray(pred_labels, dtype=np.int32).reshape(-1)
    pts = np.asarray(xyz, dtype=np.float64)
    tv_arr = np.asarray(tv, dtype=np.float64).reshape(-1)
    tm_arr = np.asarray(tm, dtype=np.float64).reshape(-1)

    rv_nodes = tv_arr > 0.5
    rv_fp_count = int(np.sum((pred > 0) & rv_nodes))
    rv_fp_rate = float(rv_fp_count / max(1, int(np.sum(rv_nodes))))

    scar_mask = pred == 1
    scar_burden = float(np.mean(scar_mask))
    bz_burden = float(np.mean(pred == 2))
    mean_tm = float(np.mean(tm_arr[scar_mask])) if np.any(scar_mask) else 0.0

    if np.any(scar_mask):
        scar_pts = pts[scar_mask]
        c = np.mean(scar_pts, axis=0, keepdims=True)
        radii = np.linalg.norm(scar_pts - c, axis=1)
        compactness = float(np.mean(radii) / (np.max(radii) + 1e-8))
    else:
        compactness = 0.0

    return {
        "rv_fp_count": rv_fp_count,
        "rv_fp_rate": rv_fp_rate,
        "scar_burden": scar_burden,
        "bz_burden": bz_burden,
        "mean_scar_tm": mean_tm,
        "compactness": compactness,
    }


def check_bz_halo_consistency(pred_labels, xyz, tv, bz_radius_cm=0.85, tol_cm=0.05):
    """
    Verify morphological consistency between predicted Scar Core (1) and Border Zone (2):
    - Every BZ node must lie in the LV (tv < 0.5) within (bz_radius_cm + tol_cm) of a predicted Scar Core node.
    - No BZ nodes may exist when zero Scar Core nodes are predicted.
    Returns the fraction of predicted BZ nodes violating this invariant (0.0 = fully valid).
    """
    pred = np.asarray(pred_labels, dtype=np.int32).reshape(-1)
    pts = np.asarray(xyz, dtype=np.float64)
    lv = np.asarray(tv, dtype=np.float64).reshape(-1) < 0.5

    scar_idx = np.where(pred == 1)[0]
    bz_idx = np.where(pred == 2)[0]
    if bz_idx.size == 0:
        return 0.0
    if scar_idx.size == 0:
        return 1.0

    tree = cKDTree(pts[scar_idx])
    dists, _ = tree.query(pts[bz_idx], k=1)
    valid = lv[bz_idx] & (dists <= float(bz_radius_cm) + float(tol_cm))
    return float(1.0 - np.mean(valid))
