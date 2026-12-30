set -eu
# step 10
cat > models/registration.py <<'PY'
"""Material correspondences and image-space registration for a single frame."""
import numpy as np
from scipy.linalg import solve
from scipy.ndimage import distance_transform_edt, maximum_filter, minimum_filter
from scipy.optimize import linprog
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from numba import njit


def fields(frame):
    shape = np.concatenate(
        (frame["bulk"], frame["gate"][:, None, None] * frame["local"]), axis=2
    )
    phase = 6 * frame["material"]
    remainder = np.zeros((len(shape), 3, 6))
    for axis in range(3):
        remainder[:, axis, 2 * axis] = np.sin(phase[:, axis])
        remainder[:, axis, 2 * axis + 1] = np.cos(phase[:, axis])
    return np.concatenate((shape, remainder), axis=2)


def material_matches(frame):
    """Fit the positive descriptor blend on each candidate mesh face."""
    faces, src, dst = (frame[key] for key in ("F", "src", "dst"))
    dictionary = src[faces]
    gram = dictionary @ dictionary.transpose(0, 2, 1)
    inverse = np.linalg.pinv(gram, hermitian=True)
    dots = (src @ dst.T)[faces]
    blend = inverse @ dots
    norm = np.sum(blend * dots, axis=1)
    valid = np.min(blend, axis=1) >= -0.035
    selected = np.argmax(np.where(valid, norm, -1), axis=0)
    samples = np.arange(len(dst))
    vertices = faces[selected]
    weights = np.maximum(blend[selected, :, samples], 0)
    total = weights.sum(axis=1)
    weights /= np.maximum(total[:, None], 1.e-12)
    predicted = np.einsum("mi,mij->mj", weights, src[vertices])
    similarity = np.sum(predicted * dst, axis=1) / np.maximum(
        np.linalg.norm(predicted, axis=1), 1.e-12
    )
    second = np.sort(weights, axis=1)[:, 1]
    quality = np.clip((second - .025) / .13, .03, 1.)
    quality *= np.clip((similarity - .91) / .065, 0., 1.)
    return vertices, weights, quality


def similarity_fit(x, y, weights):
    weights = weights / weights.sum(axis=-1, keepdims=True)
    xc = np.einsum("...m,...mi->...i", weights, x)
    yc = np.einsum("...m,...mi->...i", weights, y)
    dx, dy = x - xc[..., None, :], y - yc[..., None, :]
    cov = (dy * weights[..., None]).swapaxes(-1, -2) @ dx
    u, d, vh = np.linalg.svd(cov)
    sign = np.linalg.det(u @ vh)
    u[..., :, -1] *= sign[..., None]
    rotation = u @ vh
    scale = np.sum(weights * np.sum(dy * dy, axis=-1), axis=-1)
    scale /= np.maximum(d[..., 0] + d[..., 1] + sign * d[..., 2], 1.e-12)
    shift = scale[..., None] * yc - np.einsum("...ij,...j->...i", rotation, xc)
    return scale, rotation, shift


def displacement_jacobian(rotated, modes, shift):
    """Local camera rotation, scaled translation and relative depth scale."""
    count = len(rotated)
    jac = np.zeros((count, 3, 7 + modes.shape[2]))
    x, y, z = rotated.T
    jac[:, 1, 0], jac[:, 2, 0] = -z, y
    jac[:, 0, 1], jac[:, 2, 1] = z, -x
    jac[:, 0, 2], jac[:, 1, 2] = -y, x
    for axis in range(3):
        jac[:, axis, axis + 3] = 10
    jac[:, :, 6] = shift / 50
    jac[:, :, 7:] = modes
    return jac


def step_system(jac, residual, damping):
    normal = jac.T @ jac
    gradient = jac.T @ residual
    diagonal = np.maximum(np.diag(normal), 1.e-10)
    normal.flat[::len(normal) + 1] += diagonal * damping + 1.e-10
    return solve(normal, -gradient, assume_a="pos", check_finite=False)


def update(state, step, fit_remainder=True):
    scale, rotation, shift, coeff = state
    scale_change = np.clip(step[6] / 50, -.20, .20)
    new_coeff = coeff + step[7:7 + len(coeff)]
    new_coeff[:22] = np.clip(new_coeff[:22], -2., 2.)
    if fit_remainder:
        phases = new_coeff[22:].reshape(-1, 2)
        phases *= np.minimum(1., .006 / np.maximum(
            np.linalg.norm(phases, axis=1, keepdims=True), 1.e-12
        ))
    return (np.clip(scale * (1 + scale_change), .69, 1.41),
            Rotation.from_rotvec(step[:3]).as_matrix() @ rotation,
            shift * (1 + scale_change) + 10 * step[3:6], new_coeff)


def initialize(frame, basis):
    vertices, weights, quality = material_matches(frame)
    x = np.einsum("mi,mij->mj", weights, frame["V"][vertices])
    modes = np.einsum("mi,mijk->mjk", weights, basis[vertices])
    y = frame["target"]
    if len(y) < 100:
        idx = np.argmax(frame["src"] @ frame["dst"].T, axis=0)
        s, r, t = similarity_fit(frame["V"][idx], y, np.ones(len(y)))
        s = float(np.clip(s, .69, 1.41))
        t = (s * y - frame["V"][idx] @ r.T).mean(axis=0)
        return s, r, t, np.zeros(basis.shape[2])
    if quality.sum() < 8:
        quality = np.maximum(quality, .03)
    rng = np.random.default_rng(312)
    groups = rng.choice(len(x), (900, 4), p=quality / quality.sum())
    scales, rotations, shifts = similarity_fit(
        x[groups], y[groups], np.ones(groups.shape)
    )
    good = (scales >= .65) & (scales <= 1.47)
    if not good.any():
        s, r, t = similarity_fit(x, y, quality)
        s = float(np.clip(s, .69, 1.41))
        t = np.average(s * y - x @ r.T, axis=0, weights=quality)
    else:
        scales, rotations, shifts = scales[good], rotations[good], shifts[good]
        delta = x @ rotations.transpose(0, 2, 1)
        delta += shifts[:, None, :] - scales[:, None, None] * y
        error = np.sum(delta * delta, axis=2)
        best = np.argmax(np.exp(-error / 55) @ quality)
        s, r, t = scales[best], rotations[best], shifts[best]
    state = (s, r, t, np.zeros(basis.shape[2]))
    for iteration in range(34):
        s, r, t, coeff = state
        rotated = (x + modes @ coeff) @ r.T
        residual = rotated + t - s * y
        limit = max(.62, 7. * .86 ** iteration)
        robust = quality / (1 + (np.linalg.norm(residual, axis=1) / limit) ** 2) ** 2
        jac = displacement_jacobian(rotated, r @ modes, t)
        jac[:, :, 6] -= s * y / 50
        jac *= np.sqrt(robust)[:, None, None]
        weighted = residual * np.sqrt(robust[:, None])
        prior = np.zeros((len(coeff), jac.shape[2]))
        prior[:, 7:] = np.diag(np.r_[np.full(22, .16), np.full(6, 30.)])
        step = step_system(
            np.vstack((jac.reshape(-1, jac.shape[2]), prior)),
            np.r_[weighted.ravel(), prior[:, 7:] @ coeff],
            .0002,
        )
        state = update(state, step * .85)
    return state


@njit
def raster(camera, screen, faces, height, width, contour):
    depth = np.full((height, width), np.inf)
    hit = np.full((height, width), -1, dtype=np.int32)
    bary = np.zeros((height, width, 3))
    signed = np.full((height, width), -10.)
    edge = np.full((height, width, 2), -1, dtype=np.int32)
    edge_normal = np.zeros((height, width, 2))
    edge_fraction = np.zeros((height, width))
    margin = 2.1 if contour else 0.
    for fi in range(len(faces)):
        a, b, c = faces[fi]
        if min(camera[a, 2], camera[b, 2], camera[c, 2]) <= 1:
            continue
        ax, ay = screen[a]
        bx, by = screen[b]
        cx, cy = screen[c]
        div = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
        if abs(div) < 1.e-10:
            continue
        x0 = max(0, int(np.ceil(min(ax, bx, cx) - margin)))
        x1 = min(width - 1, int(np.floor(max(ax, bx, cx) + margin)))
        y0 = max(0, int(np.ceil(min(ay, by, cy) - margin)))
        y1 = min(height - 1, int(np.floor(max(ay, by, cy) + margin)))
        ia = 1. / camera[a, 2]
        ib = 1. / camera[b, 2]
        ic = 1. / camera[c, 2]
        if contour:
            la = np.hypot(cx - bx, cy - by)
            lb = np.hypot(ax - cx, ay - cy)
            lc = np.hypot(bx - ax, by - ay)
            da, db, dc = abs(div) / la, abs(div) / lb, abs(div) / lc
            orientation = 1. if div > 0 else -1.
        for row in range(y0, y1 + 1):
            for col in range(x0, x1 + 1):
                wb = ((col - ax) * (cy - ay) - (row - ay) * (cx - ax)) / div
                wc = ((bx - ax) * (row - ay) - (by - ay) * (col - ax)) / div
                wa = 1. - wb - wc
                if min(wa, wb, wc) >= -1.e-10:
                    z = 1. / (wa * ia + wb * ib + wc * ic)
                    if z < depth[row, col]:
                        depth[row, col] = z
                        hit[row, col] = fi
                        bary[row, col, 0] = wa * ia * z
                        bary[row, col, 1] = wb * ib * z
                        bary[row, col, 2] = wc * ic * z
                if contour:
                    sa, sb, sc = wa * da, wb * db, wc * dc
                    distance = min(sa, sb, sc)
                    if distance > signed[row, col]:
                        signed[row, col] = distance
                        if sa <= sb and sa <= sc:
                            i, j, length = b, c, la
                        elif sb <= sc:
                            i, j, length = c, a, lb
                        else:
                            i, j, length = a, b, lc
                        ex = screen[j, 0] - screen[i, 0]
                        ey = screen[j, 1] - screen[i, 1]
                        edge[row, col, 0], edge[row, col, 1] = i, j
                        edge_normal[row, col, 0] = -orientation * ey / length
                        edge_normal[row, col, 1] = orientation * ex / length
                        edge_fraction[row, col] = (
                            (col - screen[i, 0]) * ex + (row - screen[i, 1]) * ey
                        ) / (length * length)
    return depth, hit, bary, signed, edge, edge_normal, edge_fraction
PY
# step 11
cat >> models/registration.py <<'PY'


def ray_derivatives(camera, jac, faces, hit, bary, rows, cols, rays):
    indices = faces[hit[rows, cols]]
    p = camera[indices]
    a, b = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    normal = np.cross(a, b)
    ray = rays[rows, cols]
    denominator = np.einsum("mi,mi->m", normal, ray)
    denominator = np.copysign(np.maximum(np.abs(denominator), 1.e-11), denominator)
    direction = normal / denominator[:, None]
    direction = np.clip(direction, -1.e4, 1.e4)
    dp = np.einsum("mi,mijk->mjk", bary[rows, cols], jac[indices])
    dz = np.einsum("mi,mik->mk", direction, dp)
    return indices, a, b, normal, ray, dp, dz


def descriptor_system(src, dst, inputs, weights):
    indices, a, b, normal, ray, dp, dz = inputs
    source = src[indices]
    blend = np.einsum("mi,mij->mj", weights, source)
    magnitude = np.linalg.norm(blend, axis=1)
    predicted = blend / magnitude[:, None]
    error = predicted - dst
    error_norm = np.linalg.norm(error, axis=1)
    if len(error_norm) == 0:
        return np.empty((0, dp.shape[-1])), np.empty(0)
    nearby = error_norm < .23
    noise = np.clip(
        np.median(error_norm[nearby]) / np.sqrt(src.shape[1] - 1)
        if nearby.sum() > 30 else .025, .0025, .027
    )
    cutoff = min(.62, max(.08, 9.5 * noise))
    weight = np.maximum(0., 1. - (error_norm / cutoff) ** 2)
    use = weight > .015
    if not use.any():
        return np.empty((0, dp.shape[-1])), np.empty(0)
    a, b, normal = a[use], b[use], normal[use]
    ray, dp, dz = ray[use], dp[use], dz[use]
    relative = ray[:, :, None] * dz[:, None, :] - dp
    normal_sq = np.maximum(np.sum(normal * normal, axis=1), 1.e-16)
    gradients = np.stack((np.cross(b, normal), np.cross(normal, a)), axis=1)
    duv = (gradients @ relative) / normal_sq[:, None, None]
    design = (source[use, 1:] - source[use, :1]).transpose(0, 2, 1)
    design -= predicted[use, :, None] * np.einsum(
        "mi,mik->mk", predicted[use], design
    )[:, None, :]
    factor = weight[use] / (noise * magnitude[use])
    return ((design @ duv) * factor[:, None, None]).reshape(-1, dp.shape[-1]), (
        error[use] * (weight[use] / noise)[:, None]
    ).ravel()


def drift_candidate(image, valid, sigma):
    """Look for coherent range error after removing gross depth outliers."""
    h, w = image.shape
    count = int(valid.sum())
    if count < 500:
        return None
    signal = np.where(valid, image, 0.)
    transform = np.fft.rfft2(signal, s=(4 * h, 4 * w), axes=(0, 1))
    fy = np.fft.fftfreq(4 * h) * h
    fx = np.fft.rfftfreq(4 * w) * w
    amplitude = 2 * np.abs(transform) / count
    frequency = np.hypot(fx[None, :], fy[:, None])
    amplitude[(frequency < .65) | (frequency > max(h, w) * .55)] = 0
    y, x = np.unravel_index(np.argmax(amplitude), amplitude.shape)
    if amplitude[y, x] < max(.003, 6.5 * sigma / np.sqrt(count)):
        return None
    return np.array([fx[x], fy[y]])


def refine(frame, basis, state, iterations, remove_remainder=True):
    v, faces, k = (frame[key] for key in ("V", "F", "K"))
    depth, mask, src, dst = (frame[key] for key in ("depth", "mask", "src", "dst"))
    h, w = depth.shape
    row, col = np.indices(depth.shape)
    rays = np.stack(((col-k[0, 2])/k[0, 0], (row-k[1, 2])/k[1, 1],
                     np.ones(depth.shape)), axis=-1)
    sample_r, sample_c = np.nonzero(depth > 0)
    sample_r, sample_c = sample_r[frame["sample"]], sample_c[frame["sample"]]
    boundary_band = (maximum_filter(mask, size=5) != minimum_filter(mask, size=5))
    near_observed = distance_transform_edt(~mask) <= 2.3
    drift_frequency = None
    drift_coeff = np.zeros(2)
    contour_start = max(5, iterations // 2)
    negative = None
    last = iterations + (10 if remove_remainder else 0)
    phase_size = basis.shape[2]
    ideal = None
    all_xy = np.stack(((col - (w - 1) / 2) / w, (row - (h - 1) / 2) / h), axis=-1)
    drift_center = np.zeros(2)

    for i in range(last):
        if i == iterations:
            ideal_s, ideal_r, ideal_t, ideal_coeff = state
            ideal = (v + basis @ ideal_coeff) @ ideal_r.T + ideal_t
            basis = basis[:, :, :22]
            state = ideal_s, ideal_r, ideal_t, ideal_coeff[:22].copy()
        s, r, t, coeff = state
        rotated = (v + basis @ coeff) @ r.T
        camera = rotated + t
        screen = camera[:, :2] / np.maximum(camera[:, 2:], 1.)
        screen = screen * np.array([k[0, 0], k[1, 1]]) + k[:2, 2]
        with_contour = i >= contour_start
        predicted, hit, bary, signed, edge, normal, fraction = raster(
            camera, screen, faces, h, w, with_contour
        )
        in_depth = (depth > 0) & mask & (hit >= 0)
        dr, dc = np.nonzero(in_depth)
        if len(dr) < 25:
            break
        param_count = 7 + len(coeff)
        vertex_jac = displacement_jacobian(rotated, r @ basis, t)
        picked = hit[sample_r, sample_c] >= 0
        sr, sc = sample_r[picked], sample_c[picked]
        material_jac, material_error = descriptor_system(
            src, dst[picked], ray_derivatives(
                camera, vertex_jac, faces, hit, bary, sr, sc, rays
            ), bary[sr, sc]
        )
        dep_jac = ray_derivatives(camera, vertex_jac, faces, hit, bary, dr, dc, rays)[-1]
        observed = s * depth[dr, dc]
        dep_jac[:, 6] -= observed / 50
        error = predicted[dr, dc] - observed
        if drift_frequency is not None:
            xy = all_xy[dr, dc]
            arg = 2 * np.pi * (xy @ drift_frequency)
            wave = np.column_stack((np.sin(arg), np.cos(arg)))
            current = np.abs(error + (wave - drift_center) @ drift_coeff) < .22
            if np.any(current):
                drift_center = wave[current].mean(axis=0)
            wave -= drift_center
            error += wave @ drift_coeff
        center = np.median(error)
        sigma = np.clip(1.4826 * np.median(np.abs(error - center)), .009, 2.)
        if i in (contour_start + 2, iterations - 6) and drift_frequency is None:
            inlier = np.abs(error - center) < max(.043, 2.7 * sigma)
            residual_image = np.zeros_like(depth)
            valid = np.zeros_like(mask)
            valid[dr[inlier], dc[inlier]] = True
            residual_image[dr[inlier], dc[inlier]] = error[inlier] - center
            drift_frequency = drift_candidate(residual_image, valid, sigma)
            if drift_frequency is not None:
                xy = all_xy[dr, dc]
                arg = 2 * np.pi * (xy @ drift_frequency)
                wave = np.column_stack((np.sin(arg), np.cos(arg)))
                drift_center = wave[inlier].mean(axis=0)
                wave -= drift_center
        if drift_frequency is not None:
            slope = 2 * np.pi * (drift_coeff[0] * np.cos(arg) -
                                 drift_coeff[1] * np.sin(arg))
            drift_jac = xy * slope[:, None]
            drift_jac -= drift_jac.mean(axis=0)
            dep_jac = np.column_stack((dep_jac, wave, drift_jac))
            material_jac = np.pad(material_jac, ((0, 0), (0, 4)))
        early = max(.0, .85 * .73 ** i)
        cutoff = max(.048, early, 4.7 * sigma)
        robust = np.maximum(0., 1. - (error / cutoff) ** 2)
        # Tangent rays and discontinuities have a smaller basin of validity.
        if with_contour:
            robust *= np.clip((signed[dr, dc] + .03) / .20, .15, 1.)
        factor = robust / max(sigma, .018, early * .23)
        jacobians = [dep_jac * factor[:, None], material_jac]
        residuals = [error * factor, material_error]
        num_parameters = dep_jac.shape[1]

        if with_contour:
            if negative is None or i == iterations - 5:
                negative = (~mask & boundary_band & near_observed & (signed < .11))
            margin = .006 if i >= iterations - 6 else .002
            positive_active = mask & (signed < margin) & (signed > -.9)
            negative_active = negative & (signed > -margin) & (signed < .24)
            er, ec = np.nonzero(positive_active | negative_active)
            e = edge[er, ec]
            f = fraction[er, ec]
            n = normal[er, ec]
            ep = camera[e]
            image_jac = vertex_jac[:, :2] - (
                camera[:, :2, None] / camera[:, 2, None, None]
            ) * vertex_jac[:, 2:3]
            image_jac *= np.array([k[0, 0], k[1, 1]])[None, :, None]
            image_jac /= camera[:, 2, None, None]
            edge_motion = (1 - f[:, None, None]) * image_jac[e[:, 0]]
            edge_motion += f[:, None, None] * image_jac[e[:, 1]]
            image_equations = -np.einsum("mi,mik->mk", n, edge_motion)
            contour_residual = signed[er, ec] - np.where(mask[er, ec], margin, -margin)
            contour_sigma = .019 if i < iterations - 6 else .006
            strength = 1. / contour_sigma
            # An occluder may share pixels with the predicted external boundary.
            reliability = np.where(mask[er, ec], 1., 1. / (
                1. + (np.maximum(contour_residual, 0.) / .07) ** 4
            ))
            jacobians.append(np.pad(image_equations * (strength * reliability)[:, None],
                                    ((0, 0), (0, num_parameters - param_count))))
            residuals.append(contour_residual * strength * reliability)

        if len(coeff) == phase_size:
            prior = np.zeros((6, num_parameters))
            prior[:, param_count-6:param_count] = np.eye(6) / .0045
            jacobians.append(prior)
            residuals.append(coeff[-6:] / .0045)
        if ideal is not None:
            # Preserve the inferred material placement while dropping the nuisance fields.
            jacobians.append(np.pad(vertex_jac[::3].reshape(-1, param_count) / .24,
                                    ((0, 0), (0, num_parameters - param_count))))
            residuals.append((camera[::3] - ideal[::3]).ravel() / .24)
        if drift_frequency is not None:
            prior = np.zeros((4, num_parameters))
            prior[:, -4:] = np.diag([1/.018, 1/.018, 2., 2.])
            jacobians.append(prior)
            residuals.append(np.r_[drift_coeff / .018, 0., 0.])

        damping = max(.00000006, .001 * .68 ** i)
        step = step_system(np.vstack(jacobians), np.concatenate(residuals), damping)
        rate = .7 if i < 8 else .88
        step *= rate
        if np.linalg.norm(step[:3]) > .15:
            step *= .15 / np.linalg.norm(step[:3])
        if abs(step[6]) > 3.:
            step *= 3. / abs(step[6])
        state = update(state, step, fit_remainder=(len(coeff) == phase_size))
        if drift_frequency is not None:
            drift_coeff += step[-4:-2]
            drift_coeff *= min(1., .024 / max(np.linalg.norm(drift_coeff), 1.e-10))
            drift_frequency += np.clip(step[-2:], -.22, .22)
    return state
PY
# step 12
cat >> models/registration.py <<'PY'


def encode_pose(frame, state):
    """Choose discrete nominations and balance the rigid fit's six moments."""
    s, r, t, _ = state
    v = frame["V"]
    y = frame["target"]
    if len(y) < 100:
        idx = np.argmax(frame["src"] @ frame["dst"].T, axis=0)
        return s, idx, np.ones(len(y))
    placed = v @ r.T + t
    tree = cKDTree(placed)
    rng = np.random.default_rng(482)
    center = placed.mean(axis=0)
    mass = 36.
    best = None
    for expansion, offset in (
        (10, 0.), (16, .018), (16, -.018), (22, .04), (22, -.04),
        (36, .065), (36, -.065), (50, 0.), (55, .10), (55, -.10)
    ):
        scale = float(np.clip(s * (1 + offset), .5, 2.))
        target = scale * y
        ranks = tree.query(target, k=min(expansion, len(v)))[1]
        rank = (rng.random(len(y)) ** 1.6 * ranks.shape[1]).astype(int)
        index = ranks[np.arange(len(y)), rank]
        residual = target - placed[index]
        torque = np.cross(placed[index] - center, residual)
        equations = np.column_stack((residual, torque / 35)).T
        cost = np.linalg.norm(residual, axis=1) ** 2
        if best is None:
            # Retain a usable correspondence set even for unusually shallow views.
            weights = np.exp(-np.minimum(cost / 30., 30.))
            best = (scale, index, weights)
        result = linprog(
            cost, A_eq=np.vstack((equations, np.ones(len(y)))),
            b_eq=np.r_[np.zeros(6), mass], bounds=(0., 1.), method="highs",
            options={"threads": 1},
        )
        if result.success:
            weights = np.clip(result.x, 0., 1.)
            use = weights > 1.e-10
            if np.unique(index[use]).size >= 12:
                x = v[index[use]]
                yy = target[use]
                ww = weights[use] / weights[use].sum()
                cov = ((yy - ww @ yy) * ww[:, None]).T @ (x - ww @ x)
                if np.linalg.cond(cov) < 80000:
                    return scale, index, weights
    scale, index, weights = best
    if weights.sum() < 1.:
        weights[np.argsort(weights)[-40:]] = 1.
    if np.unique(index[weights > 0]).size < 12:
        index = np.argmax(frame["src"] @ frame["dst"].T, axis=0)
    return scale, index, weights
PY
python3 - <<'PY'
from pathlib import Path
p = Path('models/matching.py')
s = p.read_text().replace('import numpy as np\n', '')
s = s.replace('from torch import nn\n', 'from torch import nn\nfrom .registration import encode_pose, fields, initialize, refine\n')
s = s.replace('        raise NotImplementedError("complete Matching.forward")', '''        basis = fields(frame)
        state = initialize(frame, basis)
        if len(frame["target"]) >= 100:
            state = refine(frame, basis, state, iterations=22, remove_remainder=False)
        return encode_pose(frame, state)''')
p.write_text(s)
p = Path('models/deform.py')
s = p.read_text().replace('import numpy as np\n', '''import numpy as np
from scipy.spatial.transform import Rotation
from .registration import fields, initialize, refine
''')
s = s.replace('        raise NotImplementedError("complete Deformation.register")', '''        s0, r0, t0 = initial
        if len(frame["target"]) < 100:
            return s0, np.zeros(3), np.zeros(3), np.zeros(6), np.zeros(16)
        basis = fields(frame)
        state = initialize(frame, basis)
        s, r, t, coeff = refine(frame, basis, state, iterations=34)
        angles = Rotation.from_matrix(r @ r0.T).as_euler("XYZ")
        return s, angles, np.clip(t - t0, -120, 120), coeff[:6], coeff[6:22]''')
p.write_text(s)
PY
# step 21
python3 - <<'PY'
from pathlib import Path
p=Path('models/registration.py')
s=p.read_text().replace('from scipy.linalg import solve','from scipy.linalg import cholesky, solve, solve_triangular').replace('from scipy.optimize import linprog','from scipy.optimize import linprog, lsq_linear')
s=s.replace('def step_system(jac, residual, damping):','def step_system(jac, residual, damping, coeff):')
s=s.replace('    return solve(normal, -gradient, assume_a="pos", check_finite=False)','''    step = solve(normal, -gradient, assume_a="pos", check_finite=False)
    low = np.full(len(step), -np.inf)
    high = np.full(len(step), np.inf)
    low[7:29] = -2. - coeff[:22]
    high[7:29] = 2. - coeff[:22]
    if len(coeff) > 22:
        low[29:35] = -.006 - coeff[22:]
        high[29:35] = .006 - coeff[22:]
    if np.any(step < low) or np.any(step > high):
        root = cholesky(normal, check_finite=False)
        rhs = solve_triangular(root.T, -gradient, lower=True, check_finite=False)
        step = lsq_linear(root, rhs, bounds=(low, high), method="bvls").x
    return step''')
s=s.replace('            .0002,','            .0002, coeff,')
s=s.replace('np.full(22, .16)', 'np.full(22, .32)')
s=s.replace('np.concatenate(residuals), damping)', 'np.concatenate(residuals), damping, coeff)')
s=s.replace('            options={"threads": 1},\n','')
p.write_text(s)
PY
# step 28
python3 - <<'PY'
from pathlib import Path
p=Path('models/registration.py')
s=p.read_text().replace('from scipy.optimize import linprog, lsq_linear','from scipy.optimize import linprog, lsq_linear, minimize')
s=s.replace('def step_system(jac, residual, damping, coeff):','def step_system(jac, residual, damping, coeff, contour=None):')
s=s.replace('    if np.any(step < low) or np.any(step > high):','''    if contour is not None:
        matrix, target, strength, max_force = contour
        root = cholesky(normal, check_finite=False)
        normalized = solve_triangular(root.T, matrix.T, lower=True, check_finite=False)
        violation = target - matrix @ step
        active = violation > -.075
        normalized = normalized[:, active]
        violation = violation[active]
        ridge = 1. / strength[active] ** 2
        if len(violation) and np.max(violation) > 0.:
            gram = normalized.T @ normalized
            gram.flat[::len(gram) + 1] += ridge
            diagonal = np.sqrt(np.diag(gram))
            gram /= diagonal[:, None] * diagonal
            linear = violation / diagonal

            def dual(multiplier):
                gradient = gram @ multiplier
                return .5 * (multiplier @ gradient) - linear @ multiplier, gradient - linear

            optimum = minimize(
                dual, np.zeros_like(linear), jac=True, method="L-BFGS-B",
                bounds=list(zip(np.zeros_like(linear), max_force[active] * diagonal)),
                options={"maxiter": 150, "gtol": 1.e-9, "ftol": 1.e-15},
            )
            correction = normalized @ (optimum.x / diagonal)
            step += solve_triangular(root, correction, check_finite=False)
    if np.any(step < low) or np.any(step > high):''')
s=s.replace('        robust = np.maximum(0., 1. - (error / cutoff) ** 2)\n', '''        if i < 7 or sigma > .13:
            robust = np.maximum(0., 1. - (error / cutoff) ** 2)
        else:
            outlier_fraction = np.clip(np.mean(np.abs(error) > 4 * sigma), .012, .24)
            noise = max(.009, sigma / (1 + .95 * outlier_fraction))
            exponent = .5 * np.minimum((error / noise) ** 2, 100.)
            ratio = (outlier_fraction / (1 - outlier_fraction)) * noise * np.sqrt(2 * np.pi) / 36
            robust = 1 / np.sqrt(1 + ratio * np.exp(exponent))
''')
a=s.index('        if with_contour:\n            if negative')
b=s.index('        if len(coeff) == phase_size:',a)
s=s[:a]+'''        contour = None
        if with_contour:
            if negative is None or i == iterations - 6:
                deep_missing = ~mask & (distance_transform_edt(hit >= 0) > 2.4)
                clear = distance_transform_edt(~deep_missing) > 3.1 if deep_missing.any() else True
                negative = (~mask & boundary_band & near_observed & clear & (signed < .12))
            margin = .004 if i >= iterations - 6 else .001
            er, ec = np.nonzero(((mask & (signed > -.65)) | negative) & (np.abs(signed) < .27))
            e = edge[er, ec]
            f = fraction[er, ec]
            n = normal[er, ec]
            image_jac = vertex_jac[:, :2] - (
                camera[:, :2, None] / camera[:, 2, None, None]
            ) * vertex_jac[:, 2:3]
            image_jac *= np.array([k[0, 0], k[1, 1]])[None, :, None]
            image_jac /= camera[:, 2, None, None]
            edge_motion = (1 - f[:, None, None]) * image_jac[e[:, 0]]
            edge_motion += f[:, None, None] * image_jac[e[:, 1]]
            image_equations = -np.einsum("mi,mik->mk", n, edge_motion)
            orientation = np.where(mask[er, ec], 1., -1.)
            strength = np.full(len(er), 380. if i >= iterations - 6 else 95.)
            max_force = np.where(mask[er, ec], 9000., 140.)
            contour = (
                np.pad(image_equations * orientation[:, None],
                       ((0, 0), (0, num_parameters - param_count))),
                margin - signed[er, ec] * orientation, strength, max_force
            )

'''+s[b:]
s=s.replace('np.concatenate(residuals), damping, coeff)', 'np.concatenate(residuals), damping, coeff, contour)')
p.write_text(s)
PY
# step 31
python3 - <<'PY'
from pathlib import Path
p=Path('models/registration.py')
s=p.read_text().replace('        dep_jac[:, 6] -= observed / 50','''        # Use the model range in the scale derivative. Differentiating with
        # the noisy observation here gives a systematic shrinkage of scale.
        dep_jac[:, 6] -= predicted[dr, dc] / 50''')
s=s.replace('            er, ec = np.nonzero(((mask & (signed > -.65)) | negative) & (np.abs(signed) < .27))','''            near_rendered_edge = distance_transform_edt(hit >= 0) <= 2.
            positive = mask & near_rendered_edge & (signed > -.65)
            er, ec = np.nonzero((positive | negative) & (np.abs(signed) < .27))''')
p.write_text(s)
PY
# step 36
python3 - <<'PY'
from pathlib import Path
p=Path('models/registration.py')
s=p.read_text().replace('from scipy.spatial import cKDTree','from scipy.special import ndtri\nfrom scipy.spatial import cKDTree')
s=s.replace('    cutoff = min(.62, max(.08, 9.5 * noise))\n    weight = np.maximum(0., 1. - (error_norm / cutoff) ** 2)','''    inner = max(.027, 6.8 * noise)
    outer = max(.065, 10.5 * noise)
    weight = np.clip((outer - error_norm) / (outer - inner), 0., 1.)''')
s=s.replace('''        if i < 7 or sigma > .13:
            robust = np.maximum(0., 1. - (error / cutoff) ** 2)
        else:''','''        noise = sigma
        if i < 7 or sigma > .13:
            robust = np.maximum(0., 1. - (error / cutoff) ** 2)
        else:''')
s=s.replace('            noise = max(.009, sigma / (1 + .95 * outlier_fraction))','            noise = max(.009, sigma * .67449 / ndtri(.5 + .25 / (1 - outlier_fraction)))')
s=s.replace('        factor = robust / max(sigma, .018, early * .23)','        factor = robust / max(noise, .009, early * .23)')
p.write_text(s)
PY
# step 45
python3 - <<'PY'
from pathlib import Path
p=Path('models/registration.py')
s=p.read_text()
s=s.replace('        error = predicted[dr, dc] - observed\n', '''        error = predicted[dr, dc] - observed
        offset = np.median(error)
        spread = 1.4826 * np.median(np.abs(error - offset))
        if abs(offset) > max(.18, 2.4 * spread) and len(dr) >= 100:
            calibrated = np.clip(s + offset / np.median(depth[dr, dc]), .69, 1.41)
            error -= (calibrated - s) * depth[dr, dc]
            s = calibrated
            state = s, r, t, coeff
''')
s=s.replace('        if i in (contour_start + 2, iterations - 6) and drift_frequency is None:', '''        if i in (contour_start + 2, iterations - 6) and drift_frequency is None and sigma < .12:''')
s=s.replace('            robust *= np.clip((signed[dr, dc] + .03) / .20, .15, 1.)','            robust *= np.clip((signed[dr, dc] + .012) / .05, .24, 1.)')
p.write_text(s)
PY
# step 50
python3 - <<'PY'
from pathlib import Path
p=Path('models/registration.py')
s=p.read_text().replace('        if len(coeff) == phase_size:\n            prior', '''        shape_prior = np.zeros((22, num_parameters))
        shape_prior[:, 7:29] = np.eye(22) / 1.15
        jacobians.append(shape_prior)
        residuals.append(coeff[:22] / 1.15)
        if len(coeff) == phase_size:
            prior''')
s=s.replace('    negative = None\n', '    negative = None\n    negative_force = None\n')
s=s.replace('''                clear = distance_transform_edt(~deep_missing) > 3.1 if deep_missing.any() else True
                negative = (~mask & boundary_band & near_observed & clear & (signed < .12))''','''                clearance = (distance_transform_edt(~deep_missing) if deep_missing.any()
                             else np.full(mask.shape, np.inf))
                negative = (~mask & boundary_band & near_observed & (clearance > 3.1)
                            & (signed < .12))
                negative_force = np.where(clearance > 5.1, 2000., 140.)''')
s=s.replace('            max_force = np.where(mask[er, ec], 9000., 140.)','            max_force = np.where(mask[er, ec], 9000., negative_force[er, ec])')
p.write_text(s)
PY
# step 52
cat >> models/registration.py <<'PY'


def enforce_mesh_limits(frame, basis, rotation, shift, coeff):
    """Apply the reconstruction limits in object space, where lengths are invariant."""
    v, faces = frame["V"], frame["F"]
    displacement = basis[:, :, :22] @ coeff
    edge_pairs = faces[:, [1, 2, 0]] - faces  # Index differences are unused below.
    del edge_pairs
    original_edges = v[faces[:, [1, 2, 0]]] - v[faces]
    original_lengths = np.linalg.norm(original_edges, axis=2)
    original_normals = np.cross(original_edges[:, 0], original_edges[:, 1])

    def valid(fraction):
        shaped = v + fraction * displacement
        edges = shaped[faces[:, [1, 2, 0]]] - shaped[faces]
        lengths = np.linalg.norm(edges, axis=2)
        normals = np.cross(edges[:, 0], edges[:, 1])
        normal_lengths = np.linalg.norm(normals, axis=1)
        alignment = np.einsum("ni,ni->n", original_normals, normals)
        return (np.all(lengths >= .520000001 * original_lengths)
                and np.all(lengths <= 1.639999999 * original_lengths)
                and np.all(normal_lengths > 0.)
                and np.all(alignment >= .590000001 * normal_lengths
                           * np.linalg.norm(original_normals, axis=1)))

    if not valid(1.):
        low, high = 0., 1.
        for _ in range(28):
            midpoint = (low + high) / 2
            if valid(midpoint):
                low = midpoint
            else:
                high = midpoint
        coeff = coeff * low
        displacement = displacement * low
    shift = shift.copy()
    z = (v + displacement) @ rotation[2] + shift[2]
    shift[2] += max(0., 105.000000001 - np.min(z))
    return shift, coeff
PY
python3 - <<'PY'
from pathlib import Path
p=Path('models/registration.py')
s=p.read_text().replace('    edge_pairs = faces[:, [1, 2, 0]] - faces  # Index differences are unused below.\n    del edge_pairs\n','')
p.write_text(s)
p=Path('models/deform.py')
s=p.read_text().replace('from .registration import fields, initialize, refine','from .registration import enforce_mesh_limits, fields, initialize, refine').replace('        angles = Rotation', '        t, coeff = enforce_mesh_limits(frame, basis, r, t, coeff[:22])\n        angles = Rotation')
p.write_text(s)
PY
# step 56
python3 - <<'PY'
from pathlib import Path
p=Path('models/registration.py')
s=p.read_text().replace('residuals = [error * factor, material_error]','residuals = [error * factor, 1.5 * material_error]').replace('jacobians = [dep_jac * factor[:, None], material_jac]','jacobians = [dep_jac * factor[:, None], 1.5 * material_jac]').replace('margin = .004 if i', 'margin = .009 if i')
p.write_text(s)
PY
# step 60
sed -i 's/1.5 \* material/2.5 * material/g' models/registration.py
# step 68
python3 - <<'PY'
from pathlib import Path
p=Path('models/registration.py')
s=p.read_text().replace('''        matrix, target, strength, max_force = contour
        root = cholesky''','''        matrix, target, strength, max_force = contour
        constrained = np.flatnonzero(np.isfinite(low))
        unit = np.eye(len(step))[constrained]
        matrix = np.vstack((matrix, unit, -unit))
        target = np.r_[target, low[constrained], -high[constrained]]
        strength = np.r_[strength, np.full(2 * len(unit), 1.e5)]
        max_force = np.r_[max_force, np.full(2 * len(unit), 1.e8)]
        root = cholesky''')
s=s.replace('    if np.any(step < low) or np.any(step > high):','    if np.any(step < low - 1.e-5) or np.any(step > high + 1.e-5):')
s=s.replace('''        # Tangent rays and discontinuities have a smaller basin of validity.
        if with_contour:
            robust *= np.clip((signed[dr, dc] + .012) / .05, .24, 1.)''','''        # Tangent rays are useful once the optimizer is in the local basin.
        if with_contour and i < contour_start + 5:
            robust *= np.clip((signed[dr, dc] + .012) / .05, .24, 1.)''')
s=s.replace('2.5 * material', '1.7 * material')
p.write_text(s)
PY
# step 70
python3 - <<'PY'
from pathlib import Path
p=Path('models/registration.py')
s=p.read_text()
a=s.index('    best = None\n', s.index('def encode_pose'))
b=s.index('\n\ndef enforce_mesh_limits',a)
s=s[:a]+'''    backups = []
    for expansion, offset in (
        (10, 0.), (16, .018), (16, -.018), (22, .04), (22, -.04),
        (36, .065), (36, -.065), (50, 0.), (55, .10), (55, -.10),
        (70, .16), (70, -.16),
    ):
        scale = float(np.clip(s * (1 + offset), .5, 2.))
        target = scale * y
        ranks = tree.query(target, k=min(expansion, len(v)))[1]
        rank = (rng.random(len(y)) ** 1.6 * ranks.shape[1]).astype(int)
        index = ranks[np.arange(len(y)), rank]
        residual = target - placed[index]
        torque = np.cross(placed[index] - center, residual)
        equations = np.column_stack((residual, torque / 35)).T
        constraints = np.vstack((equations, np.ones(len(y))))
        cost = np.sum(residual ** 2, axis=1)
        rhs = np.r_[np.zeros(6), mass]
        result = linprog(cost, A_eq=constraints, b_eq=rhs, bounds=(0., 1.), method="highs")
        backups.append((scale, index, constraints, cost))
        if result.success:
            weights = np.clip(result.x, 0., 1.)
            if pose_encoding_error(placed, target, index, weights) < 1.e-3:
                return scale, index, weights

    # If the exact moments are infeasible, minimize their discrepancy.
    best_error = np.inf
    best = None
    slack = np.vstack((np.eye(6), np.zeros((1, 6))))
    for scale, index, constraints, cost in backups:
        result = linprog(
            np.r_[cost * .001, np.ones(12)],
            A_eq=np.column_stack((constraints, slack, -slack)), b_eq=rhs,
            bounds=[(0., 1.)] * len(y) + [(0., None)] * 12, method="highs",
        )
        if result.success:
            weights = np.clip(result.x[:len(y)], 0., 1.)
            error = pose_encoding_error(placed, scale * y, index, weights)
            if error < best_error:
                best_error, best = error, (scale, index, weights)
    if best is not None:
        return best
    index = np.argmax(frame["src"] @ frame["dst"].T, axis=0)
    return s, index, np.ones(len(y))


def pose_encoding_error(placed, target, index, weights):
    support = weights > 0
    if np.unique(index[support]).size < 12:
        return np.inf
    placed_match, target = placed[index[support]], target[support]
    weights = weights[support] / weights[support].sum()
    source_center, target_center = weights @ placed_match, weights @ target
    cov = ((target - target_center) * weights[:, None]).T @ (placed_match - source_center)
    u, singular, vh = np.linalg.svd(cov)
    if singular[-1] * 80000 <= singular[0]:
        return np.inf
    u[:, -1] *= np.linalg.det(u @ vh)
    rotation = u @ vh
    correction = (placed - source_center) @ (rotation - np.eye(3)).T
    correction += target_center - source_center
    return np.sqrt(np.mean(np.sum(correction ** 2, axis=1)))
'''+s[b:]
p.write_text(s)
PY
# step 74
python3 - <<'PY'
from pathlib import Path
p=Path('models/registration.py')
s=p.read_text().replace('from scipy.special import ndtri','from scipy.special import log_ndtr, ndtri')
s=s.replace('def step_system(jac, residual, damping, coeff, contour=None):','def step_system(jac, residual, damping, coeff, contour=None, average=False):')
s=s.replace('''            step += solve_triangular(root, correction, check_finite=False)
    if np.any(step''','''            step += solve_triangular(root, correction, check_finite=False)
        if average:
            # Approximate the conditional mean under the subpixel sign observations.
            mean = solve_triangular(root.T, -gradient, lower=True, check_finite=False)
            covariance = np.eye(len(mean))
            for idx in np.argsort(-violation):
                direction = normalized[:, idx]
                cross = covariance @ direction
                spread = np.sqrt(max(direction @ cross + ridge[idx], 1.e-14))
                limit = (violation[idx] - direction @ (
                    mean - solve_triangular(root.T, -gradient, lower=True, check_finite=False)
                )) / spread
                if limit < -5:
                    continue
                ratio = np.exp(-.5 * limit**2 - .5 * np.log(2 * np.pi) - log_ndtr(-limit))
                mean += cross * (ratio / spread)
                covariance -= np.outer(cross, cross) * (ratio * (ratio - limit) / spread**2)
            center_step = solve_triangular(root, mean, check_finite=False)
            if np.all(np.isfinite(center_step)):
                step = (step + center_step) / 2
    if np.any(step''')
s=s.replace('''            mean = solve_triangular(root.T, -gradient, lower=True, check_finite=False)
            covariance''','''            unconstrained = solve_triangular(root.T, -gradient, lower=True, check_finite=False)
            mean = unconstrained.copy()
            covariance''')
s=s.replace('''direction @ (
                    mean - solve_triangular(root.T, -gradient, lower=True, check_finite=False)
                )''','''direction @ (mean - unconstrained)''')
s=s.replace('np.concatenate(residuals), damping, coeff, contour)', 'np.concatenate(residuals), damping, coeff, contour, i >= iterations - 4)')
p.write_text(s)
PY
# step 83
python3 - <<'PY'
from pathlib import Path
p=Path('models/registration.py')
s=p.read_text()
s=s.replace('''    last = iterations + (10 if remove_remainder else 0)
    phase_size = basis.shape[2]
    ideal = None
''','')
s=s.replace('''    for i in range(last):
        if i == iterations:
            ideal_s, ideal_r, ideal_t, ideal_coeff = state
            ideal = (v + basis @ ideal_coeff) @ ideal_r.T + ideal_t
            basis = basis[:, :, :22]
            state = ideal_s, ideal_r, ideal_t, ideal_coeff[:22].copy()
''','''    for i in range(iterations):
''')
a=s.index('        if len(coeff) == phase_size:')
b=s.index('        if drift_frequency is not None:',a)
s=s[:a]+'''        prior = np.zeros((6, num_parameters))
        prior[:, param_count-6:param_count] = np.eye(6) / .0045
        jacobians.append(prior)
        residuals.append(coeff[-6:] / .0045)
'''+s[b:]
s=s.replace('state = update(state, step, fit_remainder=(len(coeff) == phase_size))','state = update(state, step)')
s=s.replace('    return state\n\n\ndef encode_pose', '''    if remove_remainder:
        return project_allowed(frame, basis, state)
    return state


def project_allowed(frame, full_basis, state):
    """Project the fitted shape onto the permitted modes while preserving its render."""
    s, r, t, coeff = state
    v, faces, k = (frame[key] for key in ("V", "F", "K"))
    h, w = frame["mask"].shape
    focal = np.array([k[0, 0], k[1, 1]])
    ideal = (v + full_basis @ coeff) @ r.T + t
    template = ideal[:, :2] / np.maximum(ideal[:, 2:], 1.)
    template = template * focal + k[:2, 2]
    intended = raster(ideal, template, faces, h, w, True)[1] >= 0
    observed = frame["mask"]
    outer = (maximum_filter(observed, size=5) != minimum_filter(observed, size=5))
    deep_missing = ~observed & (distance_transform_edt(intended) > 2.4)
    clearance = distance_transform_edt(~deep_missing) if deep_missing.any() else np.full((h, w), np.inf)
    negative = ~observed & outer & (clearance > 5.) & ~intended
    intended = intended | observed
    basis = full_basis[:, :, :22]
    state = s, r, t, coeff[:22].copy()
    for _ in range(7):
        _, r, t, coeff = state
        rotated = (v + basis @ coeff) @ r.T
        camera = rotated + t
        screen = camera[:, :2] / np.maximum(camera[:, 2:], 1.)
        screen = screen * focal + k[:2, 2]
        _, hit, _, signed, edge, normal, fraction = raster(camera, screen, faces, h, w, True)
        near = distance_transform_edt(hit >= 0) <= 2.
        rr, cc = np.nonzero((np.abs(signed) < .11) & (~intended | near))
        e = edge[rr, cc]
        orientation = np.where(intended[rr, cc], 1., -1.)
        vertex_jac = displacement_jacobian(rotated, r @ basis, t)
        vertex_jac[:, :, 6] = 0.
        image_jac = vertex_jac[:, :2] - (
            camera[:, :2, None] / camera[:, 2, None, None]
        ) * vertex_jac[:, 2:3]
        image_jac *= focal[None, :, None]
        image_jac /= camera[:, 2, None, None]
        f = fraction[rr, cc, None, None]
        edge_motion = (1 - f) * image_jac[e[:, 0]] + f * image_jac[e[:, 1]]
        image_equations = -np.einsum("mi,mik->mk", normal[rr, cc], edge_motion)
        reliable = observed[rr, cc] | negative[rr, cc]
        contour = (image_equations * orientation[:, None],
                   .0025 - signed[rr, cc] * orientation,
                   np.where(reliable, 3400., 2400.),
                   np.where(reliable, 2.e4, 8000.))
        step = step_system(vertex_jac.reshape(-1, vertex_jac.shape[-1]) / .04,
                           (camera - ideal).ravel() / .04, 1.e-7, coeff, contour)
        state = update(state, step * .9, fit_remainder=False)
    return state


def encode_pose''')
p.write_text(s)
PY
# step 86
python3 - <<'PY'
from pathlib import Path
p=Path('models/registration.py')
s=p.read_text().replace('''            for idx in np.argsort(-violation):
                direction''','''            for idx in np.argsort(-violation):
                if max_force[active][idx] < 500:
                    continue
                direction''')
s=s.replace('''        step = step_system(vertex_jac.reshape(-1, vertex_jac.shape[-1]) / .04,
                           (camera - ideal).ravel() / .04, 1.e-7, coeff, contour)''','''        vertices = vertex_jac.reshape(-1, vertex_jac.shape[-1]) / .04
        fixed_scale = np.eye(1, vertex_jac.shape[-1], 6)
        step = step_system(np.vstack((vertices, fixed_scale)),
                           np.r_[(camera - ideal).ravel() / .04, 0.], 1.e-7, coeff, contour)''')
s=s.replace('    intended = raster(ideal, template, faces, h, w, True)[1] >= 0','    intended = raster(ideal, template, faces, h, w, False)[1] >= 0')
s=s.replace('''        normalized = normalized[:, active]
        violation = violation[active]
        ridge = 1. / strength[active] ** 2''','''        normalized = normalized[:, active]
        violation = violation[active]
        max_force = max_force[active]
        ridge = 1. / strength[active] ** 2''')
s=s.replace('max_force[active] * diagonal', 'max_force * diagonal').replace('max_force[active][idx]', 'max_force[idx]')
p.write_text(s)
PY
# step 97
python3 - <<'PY'
from pathlib import Path
p=Path('models/registration.py')
s=p.read_text().replace('''def initialize(frame, basis):
    vertices''','''def initialize(frame, basis):
    """Estimate a rigid and deformable starting point from descriptor blends."""
    vertices''').replace('''def raster(camera, screen, faces, height, width, contour):
    depth''','''def raster(camera, screen, faces, height, width, contour):
    """Find frontmost ray intersections and supporting projected edges."""
    depth''').replace('''def refine(frame, basis, state, iterations, remove_remainder=True):
    v''','''def refine(frame, basis, state, iterations, remove_remainder=True):
    """Fit the rendered ranges, material descriptors, and observed mask jointly."""
    v''')
for name in ('matching', 'deform'):
    module = Path('models') / (name + '.py')
    module.write_text(module.read_text().replace('\nfrom .registration', '\n\nfrom .registration'))
p.write_text(s)
PY
