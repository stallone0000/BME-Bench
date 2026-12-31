"""GPL-3.0, modified 2026-12-31 for array input and polar contours."""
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
