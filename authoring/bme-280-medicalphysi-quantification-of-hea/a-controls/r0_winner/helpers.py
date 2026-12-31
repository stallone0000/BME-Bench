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


from scipy import sparse
from scipy.fft import rfft, irfft
from scipy.ndimage import gaussian_filter
from scipy.sparse.linalg import LinearOperator, cg, spsolve
from scipy.special import ndtr


def _recovery_setup(bone):
    center = np.median(bone, axis=1)
    for _ in range(6):
        distance = np.linalg.norm(bone - center[:, None], axis=-1)
        scale = np.maximum(0.18, 0.87 * np.median(distance, axis=1))
        weight = np.maximum(0., 1. - (distance / (3.5 * scale[:, None]))**2)**2
        center = (weight[..., None] * bone).sum(axis=1) / weight.sum(axis=1)[:, None]
    return np.clip(center, -2.5, 2.5)


def _recovery_geometry(surface, shift, angle):
    """Intersect the translated planning polygon with the scanner rays."""
    direction = np.stack((np.cos(angle), np.sin(angle)), axis=-1)
    vertices = surface[..., None] * direction + shift[:, None, None, :]
    azimuth = np.arctan2(vertices[..., 1], vertices[..., 0])
    deviation = (azimuth - angle + np.pi) % (2 * np.pi) - np.pi
    unwrapped = angle + deviation
    left = np.broadcast_to(np.arange(angle.size), surface.shape).copy()
    for _ in range(3):
        at_left = np.take_along_axis(unwrapped, left % angle.size, axis=-1)
        at_right = np.take_along_axis(unwrapped, (left + 1) % angle.size, axis=-1)
        at_left += (left // angle.size) * (2 * np.pi)
        at_right += ((left + 1) // angle.size) * (2 * np.pi)
        left += (at_right < angle).astype(int) - (at_left > angle).astype(int)
    j0 = left % angle.size
    j1 = (left + 1) % angle.size
    cross = vertices[..., 0] * direction[:, 1] - vertices[..., 1] * direction[:, 0]
    along = (vertices * direction).sum(axis=-1)
    c0 = np.take_along_axis(cross, j0, axis=-1)
    c1 = np.take_along_axis(cross, j1, axis=-1)
    mix = np.clip(c0 / np.where(c0 == c1, 1., c0 - c1), 0., 1.)
    return ((1 - mix) * np.take_along_axis(along, j0, axis=-1)
            + mix * np.take_along_axis(along, j1, axis=-1))


def _recovery_ring_basis(radius):
    nz = radius.shape[0]
    coord = (radius - radius.min()) / 0.80 + 1.
    base = np.floor(coord).astype(int)
    u = coord - base
    radial = np.stack(((1 - u)**3, 4 - 6*u*u + 3*u**3,
                       1 + 3*u + 3*u*u - 3*u**3, u**3), axis=-1) / 6
    indices = base[..., None] + np.arange(-1, 3)
    nr = int(indices.max()) + 1
    z = np.linspace(-1., 1., nz)[:, None, None, None]
    axial = (np.ones_like(z), z, (3*z*z - 1)/2, (5*z**3 - 3*z)/2)
    values = np.concatenate([radial * component for component in axial], axis=-1)
    columns = np.concatenate([indices + k*nr for k in range(len(axial))], axis=-1)
    basis = sparse.csr_matrix((values.ravel(), columns.ravel(),
                              16*np.arange(radius.size + 1)), shape=(radius.size, 4*nr))
    second = sparse.diags([1., -2., 1.], [0, 1, 2], shape=(nr-2, nr), format='csr')
    blocks = [smooth * (second.T @ second) + ridge * sparse.eye(nr)
              for smooth, ridge in ((2.5, .06), (6., 1.4), (12., 5.), (22., 12.))]
    group = (np.arange(nz)[:, None, None] * nr + base - 1).ravel()
    axial = np.column_stack([component.ravel() for component in axial])
    return basis, sparse.block_diag(blocks, format='csc'), group, radial.reshape(-1, 4), axial


def _recovery_ring_normal(weight, group, radial, axial, nr):
    # The axial functions are constant within each slab plane. Accumulate the
    # seven radial diagonals by plane before expanding the axial products.
    nz, n_axial = axial.shape
    tensor = (axial[:, :, None] * axial[:, None, :]).reshape(nz, -1).T
    rows, columns, values = [], [], []
    axial_index = nr * np.arange(n_axial)
    for d in range(4):
        plane_bands = np.zeros(nz*nr)
        for k in range(4-d):
            plane_bands += np.bincount(group + k, weight*radial[:, k]*radial[:, k+d],
                                       minlength=nz*nr)
        band = (tensor @ plane_bands.reshape(nz, nr))[:, :nr-d]
        radial_index = np.arange(nr-d)
        row = np.broadcast_to(axial_index[:, None, None] + radial_index,
                              (n_axial, n_axial, nr-d)).ravel()
        col = np.broadcast_to(axial_index[None, :, None] + radial_index + d,
                              (n_axial, n_axial, nr-d)).ravel()
        rows.append(row)
        columns.append(col)
        values.append(band.ravel())
        if d:
            rows.append(col)
            columns.append(row)
            values.append(band.ravel())
    return sparse.csc_matrix((np.concatenate(values),
                              (np.concatenate(rows), np.concatenate(columns))),
                             shape=(n_axial*nr, n_axial*nr))


def _recovery_profile(radius, parameters, thickness, derivatives=True):
    skin, shell, tissue, air, plastic, blur = parameters.T
    blur = blur[:, None]
    s = (skin[:, None] - radius) / blur
    a = (shell[:, None] - radius) / blur
    b = a + thickness / blur
    skin_step = ndtr(s)
    shell_band = ndtr(b) - ndtr(a)
    gain = (1 + tissue - air)[:, None]
    polymer = plastic[:, None]
    model = air[:, None] + gain * skin_step + polymer * shell_band
    if not derivatives:
        return model
    density_s = np.exp(-0.5 * s*s) * (0.3989422804014327 / blur)
    density_a = np.exp(-0.5 * a*a) * (0.3989422804014327 / blur)
    density_b = np.exp(-0.5 * b*b) * (0.3989422804014327 / blur)
    jacobian = np.stack((
        gain * density_s,
        polymer * (density_b - density_a),
        skin_step,
        1 - skin_step,
        shell_band,
        -gain * s * density_s + polymer * (a * density_a - b * density_b),
    ), axis=-1)
    return model, jacobian


def _recovery_initialize(radius, hu, nominal, plastic, blur, thickness):
    best_error = np.full(len(radius), np.inf)
    best_skin = radius[:, 16].copy()
    for offset in range(-14, 16, 2):
        skin = radius[:, 16 + offset, None]
        shell = np.maximum(skin, nominal[:, None])
        skin_step = ndtr((offset - np.arange(-16, 17)) / blur)[None, :]
        band = ndtr((shell + thickness - radius) / blur) - ndtr((shell - radius) / blur)
        residual = hu - skin_step - plastic[:, None] * band
        air = (residual * (1 - skin_step)).sum(axis=1) / ((1 - skin_step)**2).sum(axis=1)
        tissue = (residual * skin_step).sum(axis=1) / (skin_step**2).sum(axis=1)
        residual -= (np.clip(tissue, -.18, .18)[:, None] * skin_step
                     + np.clip(air, -.18, .18)[:, None] * (1 - skin_step))
        error = np.minimum(residual**2, .55 * np.abs(residual)).sum(axis=1)
        better = error < best_error
        best_error[better] = error[better]
        best_skin[better] = skin[better, 0]
    return np.column_stack((best_skin, np.maximum(best_skin, nominal),
                            np.zeros((len(radius), 2)), plastic,
                            np.full(len(radius), blur)))


def _recovery_fit(radius, hu, parameters, nominal, plastic, blur, thickness,
                  iterations):
    """Fit the two interfaces with a nonnegative air gap."""
    precision = (0.11 / np.array([3.8, .62, .10, .10, .12, .16]))**2
    identity = np.arange(6)
    gap_gradient = np.array([-1., 1., 0., 0., 0., 0.])
    for _ in range(iterations):
        model, jacobian = _recovery_profile(radius, parameters, thickness)
        residual = hu - model
        weight = 1 / np.sqrt(1 + (residual / .26)**2)
        weighted = jacobian * weight[..., None]
        normal = jacobian.transpose(0, 2, 1) @ weighted
        rhs = (weighted.transpose(0, 2, 1) @ residual[..., None])[..., 0]
        skin, shell = parameters[:, 0], parameters[:, 1]
        contact = skin >= nominal
        prior = np.column_stack((np.clip(skin, radius[:, 0] + 3, radius[:, -1] - 3),
                                 np.maximum(nominal, skin), np.zeros((len(hu), 2)),
                                 plastic, blur))
        normal[:, identity, identity] += precision
        # At contact the shell prior follows the tissue boundary.
        contact_precision = contact * precision[1] * 1.9
        normal[:, 0, 0] += contact_precision
        normal[:, 0, 1] -= contact_precision
        normal[:, 1, 0] -= contact_precision
        normal[:, 1, 1] += contact_precision - contact * precision[1]
        rhs += precision * (prior - parameters)
        contact_force = (prior[:, 1] - shell) * contact_precision
        rhs[:, 0] -= contact_force
        rhs[:, 1] += contact_force - contact * precision[1] * (prior[:, 1] - shell)
        # A small diagonal term stabilizes truncated profiles during iteration.
        normal[:, identity, identity] += .002
        directions = np.empty((len(hu), 6, 3))
        directions[..., 0] = rhs
        directions[..., 1] = gap_gradient
        directions[..., 2] = [1., 0., 0., 0., 0., 0.]
        solution = np.linalg.solve(normal, directions)
        delta, wall, variance = solution.transpose(2, 0, 1)
        # Project the step onto the allowed half-space in the local metric.
        gap = shell - skin + delta[:, 1] - delta[:, 0]
        wall_scale = np.maximum(0., -gap) / (wall[:, 1] - wall[:, 0])
        delta += wall_scale[:, None] * wall
        damping = np.maximum(1., np.max(np.abs(delta[:, :2]), axis=1) / 1.2)
        parameters += delta / damping[:, None]
        parameters[:, 0] = np.clip(parameters[:, 0], radius[:, 0] - .5, radius[:, -1] + .5)
        parameters[:, 1] = np.maximum(parameters[:, 1], parameters[:, 0])
        parameters[:, 2:4] = np.clip(parameters[:, 2:4], -.32, .32)
        parameters[:, 4] = np.clip(parameters[:, 4], .02, 1.55)
        parameters[:, 5] = np.clip(parameters[:, 5], .48, 2.8)
    return .11**2 * variance[:, 0]


def _recovery_calibration(value, weight, valid, sigmas, strength):
    weighted = np.zeros(valid.shape)
    total = np.zeros(valid.shape)
    weighted[valid] = value * weight
    total[valid] = weight
    kwargs = dict(sigma=sigmas, mode=('constant', 'wrap'))
    local = gaussian_filter(weighted, **kwargs)
    support = gaussian_filter(total, **kwargs)
    return local / (support + strength)


def _recovery_prior(shape, fractions):
    """Separable spatial components with persistent and transient time scales."""
    nt, nz, na = shape
    axial = np.subtract.outer(np.arange(nz), np.arange(nz))
    angle = 2*np.pi*np.arange(na)/na
    fractions = fractions.astype(float)
    elapsed = np.subtract.outer(fractions, fractions)
    progress = (fractions / 15.)**.75
    persistent = np.outer(progress, progress)
    linear = np.outer(fractions / 15., fractions / 15.)
    early = np.minimum(fractions / 5., 1.)
    focal_time = .85*linear + .16*np.outer(early, early)
    onset = np.minimum(fractions / 3., 1.)
    smooth_time = np.exp(-.5 * (elapsed / 5.)**2) * np.outer(onset, onset)
    independent = np.eye(nt)
    cov = np.zeros((na//2+1, nt*nz, nt*nz))
    for length_angle, length_axial, temporal in (
        (1.35, 7.5, 16.*persistent + .65*smooth_time + .35*independent),
        (.64, 4.5, 5.*persistent + .70*smooth_time + .32*independent),
        (.30, 3.0, 1.6*persistent + .36*smooth_time + .07*independent),
        (.148, 2.0, focal_time + .055*smooth_time + .016*independent),
        (.083, 1.25, .085*linear + .007*smooth_time + .003*independent),
    ):
        angular = rfft(np.exp((np.cos(angle) - 1)/length_angle**2)).real
        zcov = np.exp(-.5 * (axial / length_axial)**2)
        cov += angular[:, None, None] * np.kron(temporal, zcov)
    eig, vec = np.linalg.eigh(cov)
    eig = np.maximum(eig, .00018)
    transpose = vec.transpose(0, 2, 1)
    precision = (vec / eig[:, None, :]) @ transpose
    preconditioner = (vec / (1/eig[:, None, :] + 7.)) @ transpose
    return precision, preconditioner


def _recovery_surface(plan, shift, angle, scanner, weight, prior, previous):
    nt, nz, na = scanner.shape
    direction = np.stack((np.cos(angle), np.sin(angle)), axis=-1)
    point = scanner[..., None] * direction - shift[:, None, None, :]
    planar_radius = np.linalg.norm(point, axis=-1)
    step = angle[1]
    index = np.arctan2(point[..., 1], point[..., 0]) / step
    left = np.floor(index)
    u = index - left
    row = na*np.arange(nt*nz).reshape(nt, nz, 1)
    j0 = (row + left.astype(int) % na).ravel()
    j1 = (row + (left.astype(int) + 1) % na).ravel()
    # Reciprocal radius interpolates along a straight polygon segment in
    # these sine coordinates. Linearize that observation at the current fit.
    coefficient = np.stack((np.sin((1-u)*step), np.sin(u*step)), axis=-1) / np.sin(step)
    left_radius, right_radius = previous.ravel()[j0], previous.ravel()[j1]
    reference = np.column_stack((left_radius, right_radius))
    coefficient = coefficient.reshape(-1, 2)
    predicted = 1 / np.sum(coefficient/reference, axis=1)
    coeff = coefficient * (predicted[:, None] / reference)**2
    operator = sparse.csr_matrix((coeff.ravel(), np.column_stack((j0, j1)).ravel(),
                                  2*np.arange(scanner.size+1)),
                                 shape=(scanner.size, scanner.size))
    base = np.broadcast_to(plan, scanner.shape).ravel()
    observation = planar_radius.ravel() - predicted + operator @ (previous.ravel() - base)
    w = weight.ravel()
    precision, preconditioner = prior

    def spectral(value, matrix):
        frequency = rfft(value.reshape(nt*nz, na), axis=-1).T
        real = np.einsum('kij,kj->ki', matrix, frequency.real)
        imag = np.einsum('kij,kj->ki', matrix, frequency.imag)
        result = real + 1j*imag
        return irfft(result.T, n=na, axis=-1).ravel()

    transpose = operator.T.tocsr()

    def apply(value):
        return spectral(value, precision) + transpose @ (w * (operator @ value))

    n = scanner.size
    fit, _ = cg(LinearOperator((n, n), matvec=apply), transpose @ (w * observation),
                x0=previous.ravel() - base,
                M=LinearOperator((n, n), matvec=lambda x: spectral(x, preconditioner)),
                rtol=8e-5, maxiter=100)
    return (base + fit).reshape(scanner.shape)


def recover(case):
    """Recover a planning-frame skin polygon on every acquired slice."""
    plan = case['plan']
    nt, nz, na, _ = case['hu'].shape
    thickness = float(case['thickness'])
    angle = 2*np.pi*np.arange(na)/na
    shift = _recovery_setup(case['bone'])
    sample_radius = plan[..., None] + case['offset']
    basis, ring_penalty, ring_group, radial_basis, axial = _recovery_ring_basis(
        sample_radius)
    n_radial = basis.shape[1] // axial.shape[1]
    prior = _recovery_prior((nt, nz, na), case['fx'])
    registered = np.broadcast_to(plan, (nt, nz, na)).copy()
    scanner = _recovery_geometry(registered, shift, angle)
    observed = scanner.copy()
    weights = np.zeros_like(scanner)
    scans = []
    for t, profile in enumerate(case['hu']):
        valid = np.isfinite(profile[:, :, 0])
        radius = sample_radius[valid]
        hu = profile[valid] / 1000. + 1.
        nominal = case['mask'][valid]
        plastic = case['plastic'][valid]
        blur = float(case['sigma'][t])
        parameters = _recovery_initialize(radius, hu, nominal, plastic, blur, thickness)
        indices = np.flatnonzero(np.broadcast_to(valid[..., None], sample_radius.shape))
        design = basis[indices]
        scans.append((valid, radius, hu, nominal, plastic, blur, parameters,
                      design, design.T.tocsr(), ring_group[indices], radial_basis[indices]))

    ring_field = [None] * nt
    for cycle in range(5):
        for t, scan in enumerate(scans):
            (valid, radius, hu, nominal, plastic, blur, parameters,
             design, design_t, group, radial) = scan
            if not len(radius):
                continue
            if cycle:
                smooth = parameters.copy()
                smooth[:, 0] = scanner[t][valid]
                smooth[:, 1] = np.maximum(parameters[:, 1], smooth[:, 0])
                predicted, jac = _recovery_profile(radius, smooth, thickness)
                residual = hu - predicted
                if ring_field[t] is not None:
                    residual -= ring_field[t]
                ring_weight = (1. / (1. + (jac[..., 0] / .23)**2)
                               / np.sqrt(1 + (residual / .23)**2)).ravel()
                system = (_recovery_ring_normal(ring_weight, group, radial, axial, n_radial)
                          + ring_penalty)
                ring_update = spsolve(system.tocsc(), design_t @ (ring_weight * residual.ravel()))
                rings = (design @ ring_update).reshape(hu.shape)
                # Retain the accumulated ring estimate when forming the next update.
                ring_field[t] = rings if cycle == 1 else ring_field[t] + rings
                cleaned = hu - ring_field[t]
                # Nearby profiles constrain local resolution and shell displacement.
                skin, shell = parameters[:, 0], parameters[:, 1]
                shell_weight = np.clip((shell - skin - .2) / 1.6, 0., 1.)
                shell_offset = _recovery_calibration(
                    np.clip(shell - nominal, -1.7, 1.7), shell_weight,
                    valid, (2., 3.), .32)[valid]
                sigma_offset = _recovery_calibration(
                    parameters[:, 5] - blur, np.ones(len(radius)),
                    valid, (2., 3.5), .56)[valid]
                plastic_offset = _recovery_calibration(
                    parameters[:, 4] - plastic, .35 + .65*shell_weight,
                    valid, (2.2, 3.2), .40)[valid]
                adjusted_plastic = plastic + plastic_offset
                adjusted_nominal = nominal + shell_offset
                adjusted_blur = blur + sigma_offset
            else:
                cleaned = hu
                adjusted_nominal = nominal
                adjusted_plastic = plastic
                adjusted_blur = np.full(len(radius), blur)

            if cycle:
                stable = abs(parameters[:, 0] - scanner[t][valid]) < 1.1
                parameters[stable, 0] = scanner[t][valid][stable]
                parameters[:, 1] = np.maximum(parameters[:, 1], parameters[:, 0])
            variance = _recovery_fit(
                radius, cleaned, parameters, adjusted_nominal, adjusted_plastic, adjusted_blur,
                thickness, 6 if cycle == 0 else 3)
            model = _recovery_profile(radius, parameters, thickness, derivatives=False)
            residual = cleaned - model
            edge = np.exp(-.5 * ((radius - parameters[:, :1]) / 2.5)**2)
            scatter = (edge * np.minimum(residual**2, .22)).sum(axis=1) / edge.sum(axis=1)
            confidence = 1. / (variance * np.maximum(.84, scatter / .010) + .035**2)
            error = parameters[:, 0] - scanner[t][valid]
            if cycle:
                confidence *= 1. / np.sqrt(1. + (error / (1.25 if cycle == 1 else .8))**4)
            observed[t][valid] = parameters[:, 0]
            weights[t][valid] = confidence

        registered = _recovery_surface(plan, shift, angle, observed, weights, prior, registered)
        registered = np.clip(registered, 20., 120.)
        scanner = _recovery_geometry(registered, shift, angle)
    return registered
