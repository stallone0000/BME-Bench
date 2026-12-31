"""Independent verifier copy of the fixed measurement logic from CONTRACT.md."""
from types import SimpleNamespace
import hashlib
import numpy as np
from scipy.spatial import KDTree

STARTER_HELPERS_SHA256 = "9763bd467ccd0f0a5d2568e11e80107c299b40092fb53215b9c073ed4f1a69bf"
STARTER_HELPERS_LEN = 3951

STARTER_HELPERS_SOURCE = '''"""GPL-3.0, modified 2026-12-31 for array input and polar contours."""
from types import SimpleNamespace
import numpy as np
from scipy.spatial import KDTree

def get_contour_z_spacing(contours):
    z_vals = np.array(list(set(contours[:,2])))
    z_vals = z_vals[~(np.isnan(z_vals))]
    sorted_z = np.array(sorted(z_vals))
    diff_arr = sorted_z[:-1] - sorted_z[1:]
    return abs(np.mean(diff_arr))


def trim_contours_to_match_z(contours_1, contours_2): # 1: body, 2: PTV
    spacing_z = get_contour_z_spacing(contours_1)
    max_z = max(contours_1[:,2]) - 3*spacing_z
    min_z = min(contours_1[:,2]) + 3*spacing_z
    contours_1 = np.array([x for x in contours_1 if x[2] < max_z and x[2] > min_z])
    contours_2 = np.array([x for x in contours_2 if x[2] < max_z and x[2] > min_z])
    return contours_1, contours_2

def get_min_mandible_slice(body,mandible):
    minimum_mandible = min(mandible[:,2])
    zs_body = (body)[:,2]
    zs_body_clean = zs_body[~(np.isnan(zs_body))]
    z_position = np.argmin(abs(zs_body_clean - minimum_mandible))
    resulted_slice = zs_body_clean[z_position]
    return resulted_slice


def trim_contours_to_match_zs_neck(contours_1, contours_2,z_min,z_max): # 1: body, 2: PTV

    spacing_z = get_contour_z_spacing(contours_1)

    max_z = z_max
    min_z = z_min + 3*spacing_z

    contours_1 = np.array([x for x in contours_1 if x[2] <= max_z and x[2] >= min_z])
    contours_2 = np.array([x for x in contours_2 if x[2] <= max_z and x[2] >= min_z])
    return contours_1, contours_2

def get_dist_mask_body(mask,body):
    tree = body if isinstance(body, KDTree) else KDTree(body.points)
    d_kdtree, idx = tree.query(mask.points)

    return np.max(d_kdtree),np.mean(d_kdtree),np.std(d_kdtree)

def get_distances_of_points_from_cloud(points, cloud):
    tree = KDTree(cloud.points)
    dist_points, idxes_cloud = tree.query(points.points)
    return dist_points


def cloud(points):
    return SimpleNamespace(points=points)


def points(r):
    z, a = r.shape
    angle = 2*np.pi*np.arange(a)/a
    return np.stack((r*np.cos(angle), r*np.sin(angle),
                     np.broadcast_to(3.*np.arange(z)[:, None], r.shape)), -1).reshape(-1, 3)


def get_distances_from_contours(contours_PTV, contours_body):
    # Paired points on common rays replace the mesh membership test.
    contours_body, contours_PTV = trim_contours_to_match_z(contours_body, contours_PTV)
    inside = (contours_body[:, :2]**2).sum(1) >= (contours_PTV[:, :2]**2).sum(1)
    inner_PTV, outer_PTV = cloud(contours_PTV[inside]), cloud(contours_PTV[~inside])
    cloud_body = cloud(contours_body)
    distances = np.empty(len(inside))
    if len(outer_PTV.points) > 0:
        distances_outer = -1*get_distances_of_points_from_cloud(outer_PTV, cloud_body)
        distances_inner = get_distances_of_points_from_cloud(inner_PTV, cloud_body)
        distances[~inside], distances[inside] = distances_outer, distances_inner
    else:
        distances = get_distances_of_points_from_cloud(inner_PTV, cloud_body)
    return distances


def measure(r, case):
    z, a = r.shape
    body = points(r)
    ptv = get_distances_from_contours(points(case['target']), body)
    ptv = ptv.reshape(-1, a)[:, np.abs(np.cos(2*np.pi*np.arange(a)/a)) > .60]
    top = get_min_mandible_slice(body, case['jaw']) - 3
    neck, mask = trim_contours_to_match_zs_neck(body, points(case['mask']), 0, top)
    xy = neck[:, :2].reshape(-1, a, 2)
    area = np.sum(xy[:, :, 0]*np.roll(xy[:, :, 1], -1, 1)
                  - xy[:, :, 1]*np.roll(xy[:, :, 0], -1, 1), axis=1)/2
    # Cache the body index across mask sectors.
    tree = KDTree(neck)
    gaps = [get_dist_mask_body(cloud(s.reshape(-1, 3)), tree)[0]
            for s in np.split(mask.reshape(-1, a, 3), 8, 1)]
    return ptv, gaps, area


# Append your implementation below. The last definition of recover is used.
def recover(case):
    raise NotImplementedError("Recover registered surface radii")
'''


def verify_starter_bytes():
    raw = STARTER_HELPERS_SOURCE.encode("utf-8")
    assert len(raw) == STARTER_HELPERS_LEN, f"len mismatch {len(raw)} vs {STARTER_HELPERS_LEN}"
    digest = hashlib.sha256(raw).hexdigest()
    assert digest == STARTER_HELPERS_SHA256, f"sha mismatch {digest} vs {STARTER_HELPERS_SHA256}"


def _points(r):
    z, a = r.shape
    angle = 2.0 * np.pi * np.arange(a) / a
    return np.stack(
        (r * np.cos(angle), r * np.sin(angle), np.broadcast_to(3.0 * np.arange(z)[:, None], r.shape)),
        axis=-1,
    ).reshape(-1, 3)


def _measure_single(r, target, mask_arr, jaw):
    z, a = r.shape
    body = _points(r)
    ptv_pts = _points(target)
    # Keep planes 4 through Z-5 inclusive (z strictly between 9 and 3*(Z-4))
    z_col = body[:, 2]
    keep_z = (z_col > 9.0) & (z_col < 3.0 * (z - 4))
    body_trim = body[keep_z]
    ptv_trim = ptv_pts[keep_z]

    inside = (body_trim[:, :2] ** 2).sum(1) >= (ptv_trim[:, :2] ** 2).sum(1)
    tree_body = KDTree(body_trim)
    distances = np.empty(len(inside), dtype=np.float64)
    if np.any(~inside):
        d_out, _ = tree_body.query(ptv_trim[~inside])
        d_in, _ = tree_body.query(ptv_trim[inside])
        distances[~inside] = -d_out
        distances[inside] = d_in
    else:
        distances, _ = tree_body.query(ptv_trim)
    angle_mask = np.abs(np.cos(2.0 * np.pi * np.arange(a) / a)) > 0.60
    ptv = distances.reshape(-1, a)[:, angle_mask]

    # Neck planes: 3 through one plane below jaw inclusive
    min_jaw_z = float(np.min(jaw[:, 2]))
    z_unique = 3.0 * np.arange(z, dtype=np.float64)
    jaw_slice_z = z_unique[int(np.argmin(np.abs(z_unique - min_jaw_z)))]
    top_z = jaw_slice_z - 3.0
    neck_keep = (z_col >= 9.0) & (z_col <= top_z)
    neck = body[neck_keep]
    mask_pts = _points(mask_arr)[neck_keep]

    xy = neck[:, :2].reshape(-1, a, 2)
    area = 0.5 * np.sum(
        xy[:, :, 0] * np.roll(xy[:, :, 1], -1, axis=1)
        - xy[:, :, 1] * np.roll(xy[:, :, 0], -1, axis=1),
        axis=1,
    )
    tree_neck = KDTree(neck)
    mask_blocks = np.split(mask_pts.reshape(-1, a, 3), 8, axis=1)
    gaps = np.array([float(np.max(tree_neck.query(blk.reshape(-1, 3))[0])) for blk in mask_blocks], dtype=np.float64)
    return ptv, gaps, area


def features(r, case):
    r = np.asarray(r, dtype=np.float64)
    target = case["target"]
    mask_arr = case["mask"]
    jaw = case["jaw"]
    ptv_list, gaps_list, area_list = [], [], []
    for row in r:
        p, g, a = _measure_single(row, target, mask_arr, jaw)
        ptv_list.append(p)
        gaps_list.append(g)
        area_list.append(a)
    ptv = np.asarray(ptv_list, dtype=np.float64)
    gaps = np.asarray(gaps_list, dtype=np.float64)
    area = np.asarray(area_list, dtype=np.float64)
    _, _, ref_area = _measure_single(case["plan"], target, mask_arr, jaw)
    delta = 100.0 * (area / ref_area - 1.0)
    fx = np.asarray(case["fx"], dtype=np.float64)
    xvals = np.concatenate(([0.0], fx))
    yvals = np.vstack((np.zeros((1, delta.shape[1]), dtype=np.float64), delta))
    xc = xvals - np.mean(xvals)
    slope = (xc @ yvals) / (xc @ xc)
    trend = float(fx[-1]) * slope
    return ptv, gaps, delta, trend


def score_course(R, Y, case):
    R = np.asarray(R, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    D = R - Y
    def tail(x):
        k = (x.size + 19)//20
        return np.partition(x.ravel(), -k)[-k:].mean()
    skin = float(.5*np.abs(D).mean() + .5*tail(np.abs(D)))
    detail = float(np.mean(np.abs(D - np.roll(D, 1, axis=2))))
    max_abs_d = float(np.max(np.abs(D)))

    ptv_R, gaps_R, delta_R, trend_R = features(R, case)
    ptv_Y, gaps_Y, delta_Y, trend_Y = features(Y, case)

    miss = np.maximum(0., np.minimum(ptv_R,0.) - np.minimum(ptv_Y,0.))
    target_err = float(.5*np.abs(ptv_R - ptv_Y).mean() + .35*tail(np.abs(ptv_R - ptv_Y)) + .15*tail(miss))
    mask_err = float(np.mean(np.abs(gaps_R - gaps_Y)))
    area_err = float(np.mean(np.abs(delta_R - delta_Y)))
    trends = []
    for n in range(3, len(R)+1):
        x = np.r_[0.,case["fx"][:n]]
        w = x - x.mean()
        trends.append(x[-1]*(w[1:] @ (delta_R[:n]-delta_Y[:n]))/(w @ w))
    trend_err = float(np.mean(np.abs(trends)))
    protrusion = float(np.max(np.minimum(ptv_R, 0.0) - np.minimum(ptv_Y, 0.0)))
    return {
        "skin": skin,
        "detail": detail,
        "target": target_err,
        "mask": mask_err,
        "area": area_err,
        "trend": trend_err,
        "max_abs_d": max_abs_d,
        "protrusion": protrusion,
    }
