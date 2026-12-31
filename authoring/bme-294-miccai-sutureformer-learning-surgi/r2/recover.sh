set -eu
cat > guidance_extrapolation.py <<'PY'
"""Fit the projected needle and condition its continuation on the jig recordings."""

import cv2
import numpy as np
import torch
from scipy.linalg import cholesky, cho_factor, cho_solve, solve_triangular
from scipy.special import ndtr
from threadpoolctl import threadpool_limits


PIXELS = np.array([1263., 901.])
QUARTER_TURN = np.array([[0., -1.], [1., 0.]])
IDENTITY = np.eye(2)


def _probe_features(probe):
    # The centers of the two rest windows straddle the indentation center.
    rest = (np.median(probe[:, :7], axis=1) + np.median(probe[:, 14:], axis=1)) / 2
    change = np.median(probe[:, 7:14], axis=1) - rest
    change -= change[:-1].mean(axis=0)
    _, singular, axes = np.linalg.svd(change[:-1], full_matrices=False)
    return (change @ axes.T) / np.maximum(singular / np.sqrt(24), .065)


def _calibration(bank, displacement, probe):
    """Estimate the mean and covariance of [R * angle, contact x, contact y]."""
    count, length, _ = bank.shape
    radius = np.clip(np.median(np.linalg.norm(bank, axis=-1)), 24., 30.)
    angle = np.unwrap(np.arctan2(bank[..., 1], bank[..., 0]), axis=1)
    tracks = np.concatenate((radius * angle[..., None], displacement), axis=-1)
    third = np.diff(np.eye(length), n=3, axis=0)
    smoother = np.linalg.solve(np.eye(length) + .38 * third.T @ third, np.eye(length))
    tracks = (smoother @ tracks).reshape(count, -1)
    # Rotation begins at zero, regardless of the noisy first jig sample.
    tracks[:, 0] = 0.
    features = _probe_features(probe)
    dot = features @ features.T / features.shape[1]
    distance = np.maximum(0., dot.diagonal()[:, None] + dot.diagonal() - 2 * dot)
    centered = tracks - tracks.mean(axis=0)
    scale = np.maximum(np.sqrt(np.mean(centered.reshape(count, length, 3)**2, axis=(0, 1))), .45)
    candidates = []
    for width, ridge in ((.65, .035), (1., .025), (1.55, .015), (2.5, .009),
                         (1.15, .10), (2., .055), (4., .035)):
        kernel = 2. + .65 * dot + .18 * dot**2 + np.exp(-distance / (2 * width**2))
        system = kernel[:-1, :-1] + ridge * np.eye(count)
        inverse = cho_solve(cho_factor(system), np.eye(count))
        residual = (inverse @ tracks) / inverse.diagonal()[:, None]
        score = np.mean((residual.reshape(count, length, 3) / scale)**2)
        weights = inverse @ kernel[:-1, -1]
        # Relative process uncertainty compared with a typical held-out repeat.
        variance = max(ridge, kernel[-1, -1] + ridge - weights @ kernel[:-1, -1])
        inflation = np.clip(variance * np.median(inverse.diagonal()), .65, 5.)
        candidates.append((score, weights @ tracks, residual, inflation))
    scores = np.array([item[0] for item in candidates])
    weights = np.exp(-5 * (scores / max(scores.min(), 1e-9) - 1))
    weights /= weights.sum()
    mean = sum(w * item[1] for w, item in zip(weights, candidates))
    covariance = np.zeros((3 * length, 3 * length))
    local = np.exp(-distance[-1, :-1] / 2)
    local = .55 / count + .45 * local / max(local.sum(), 1e-9)
    for weight, (_, prediction, residual, inflation) in zip(weights, candidates):
        difference = prediction - mean
        covariance += weight * (inflation * (residual.T * local) @ residual
                                + np.outer(difference, difference))
    t = np.linspace(0, 1, length)
    lag = t[:, None] - t
    # The drive has an independent gain and smooth angular error. A small
    # covariance floor also allows contact timing to vary within a fixture.
    angular = .95**2 * np.outer(t, t) + .34**2 * np.outer(t, t)**.5 * np.exp(-.5 * (lag / .19)**2)
    covariance[0::3, 0::3] += angular
    for axis in (1, 2):
        covariance[axis::3, axis::3] += .19**2 * np.exp(-.5 * (lag / .15)**2)
    covariance += np.eye(3 * length) * .025**2
    return radius, mean.reshape(length, 3), covariance


def _image_features(images):
    rgb = images[:, :3].transpose(0, 2, 3, 1).copy()
    red, green, blue = np.moveaxis(rgb, -1, 0)
    contrast = .55 * blue + .45 * green - red
    gray = np.rint(255 * (.55 * red + .3 * green + .15 * blue)).astype(np.uint8)
    clouds = []
    masks = []
    for score, luminance in zip(contrast, gray):
        smooth = cv2.GaussianBlur(score, (3, 3), .55)
        baseline = np.median(smooth)
        peak = np.quantile(smooth, .996)
        cutoff = max(baseline + .075, baseline + .49 * (peak - baseline), -.035)
        metal = (smooth > cutoff) & (luminance > 35)
        _, labels, stats, _ = cv2.connectedComponentsWithStats(metal.astype(np.uint8))
        keep = stats[:, cv2.CC_STAT_AREA] >= 5
        keep[0] = False
        y, x = np.nonzero(keep[labels])
        clouds.append(np.column_stack((x, y)).astype(float) - 64.)
        reject = cv2.dilate(metal.astype(np.uint8), np.ones((9, 9), np.uint8))
        masks.append(((reject == 0) & (luminance > 10) & (luminance < 225)).astype(np.uint8))
    return gray, masks, clouds


def _tissue_velocity(gray, masks, coords):
    """Register the red-brown background in crop coordinates."""
    count = len(gray)
    if count < 2:
        return np.zeros(2), .52
    velocities, weights = [], []
    estimate = np.zeros(2)
    references = sorted({0, max(0, count // 2 - 1)})
    for start in references:
        mask = masks[start].copy()
        mask[:11] = mask[-11:] = 0
        mask[:, :11] = mask[:, -11:] = 0
        points = cv2.goodFeaturesToTrack(gray[start], 100, .008, 6, mask=mask)
        if points is None:
            continue
        ends = sorted({start + 1, (start + count) // 2, count - 1})
        for end in ends:
            dt = end - start
            offset = coords[start] - coords[end]
            guess = points + np.asarray(offset + dt * estimate, dtype=np.float32)
            tracked, status, error = cv2.calcOpticalFlowPyrLK(
                gray[start], gray[end], points, guess, winSize=(17, 17),
                maxLevel=2, flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
                criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 22, .015))
            xy = np.rint(tracked[:, 0]).astype(int).clip(0, 127)
            motion = (tracked[:, 0] - points[:, 0] - offset) / dt
            good = (status[:, 0] != 0) & (error[:, 0] < 25)
            good &= (xy.min(axis=1) >= 10) & (xy.max(axis=1) <= 117)
            good &= masks[end][xy[:, 1], xy[:, 0]] != 0
            good &= np.linalg.norm(motion, axis=1) < 2.45
            if good.sum() < 5:
                continue
            motion = motion[good]
            center = np.median(motion, axis=0)
            deviation = np.linalg.norm(motion - center, axis=1)
            inliers = deviation < max(.12, min(.65, 2.8 * np.median(deviation)))
            if inliers.sum() < 5:
                continue
            center = np.mean(motion[inliers], axis=0)
            scatter = np.median(deviation[inliers])
            weight = min(inliers.sum(), 50) / (.04 + scatter)**2
            velocities.append(center)
            weights.append(weight)
            estimate = center
    if not weights:
        return np.zeros(2), .56
    velocities, weights = np.array(velocities), np.array(weights)
    reference = velocities[weights.argmax()]
    weights *= np.exp(-.5 * (np.linalg.norm(velocities - reference, axis=1) / .23)**2)
    estimate = np.average(velocities, axis=0, weights=weights)
    spread = np.average(np.linalg.norm(velocities - estimate, axis=1), weights=weights)
    return estimate, np.clip(.018 + spread, .025, .28)


def _unit(angle):
    return np.stack((np.cos(angle), np.sin(angle)), axis=-1)


def _initial_projections(clouds, coords, angles, contact, radius, drift, pins):
    """Use individual ellipse fits to initialize the shared projection."""
    candidates = [[], []]
    for i, cloud in enumerate(clouds):
        if len(cloud) < 24:
            continue
        points = cloud.astype(np.float32)
        for fit in (cv2.fitEllipseDirect, cv2.fitEllipseAMS):
            try:
                center, diameters, rotation = fit(points)
            except cv2.error:
                continue
            if not np.isfinite([*center, *diameters, rotation]).all():
                continue
            if max(diameters) < radius or min(diameters) < radius * .35:
                continue
            ratio = np.clip(np.array(diameters) / max(diameters), .45, 1.)
            axis = _unit(np.deg2rad(rotation))
            ellipse = np.column_stack((axis, QUARTER_TURN @ axis)) * ratio
            phase = np.linalg.solve(ellipse, -np.array(center))
            phase /= max(np.linalg.norm(phase), 1e-6)
            if np.linalg.norm(phase) < .5:
                continue
            u = _unit(angles[i])
            rotate_from = np.column_stack((u, QUARTER_TURN @ u)).T
            for j, sign in enumerate((1, -1)):
                candidates[j].append(ellipse @ np.column_stack(
                    (phase, sign * QUARTER_TURN @ phase)) @ rotate_from)
    for j, sign in enumerate((1, -1)):
        for phi in np.arange(12) * (np.pi / 6):
            axis = _unit(phi)
            candidates[j].append(np.column_stack((axis, sign * QUARTER_TURN @ axis)))

    time = np.arange(len(coords))
    radii = _unit(angles)
    profile = contact + radius * radii
    point_frames = np.repeat(time, [len(c[::10]) for c in clouds])
    points = np.concatenate([c[::10] + xy for c, xy in zip(clouds, coords)])
    ranked = []
    for group in candidates:
        best = None
        for projection in group:
            center = np.mean(coords[pins] - time[pins, None] * drift -
                             profile[pins] @ projection.T, axis=0)
            centers = center + time[:, None] * drift + contact @ projection.T
            jig = (points - centers[point_frames]) @ np.linalg.inv(projection).T
            tangent = radii @ QUARTER_TURN.T
            radial = np.abs(np.linalg.norm(jig, axis=1) - radius)
            arc = np.maximum(0., np.sum(jig * tangent[point_frames], axis=1) - 1.)
            mismatch = centers[pins] + radius * radii[pins] @ projection.T - coords[pins]
            image_cost = np.mean(np.minimum(radial, 12.) + .7 * np.minimum(arc, 12.)) if len(points) else 0.
            cost = image_cost + .8 * np.mean(np.linalg.norm(mismatch, axis=1))
            if best is None or cost < best[0]:
                best = cost, center, projection
        ranked.append(best)
    return sorted(ranked, key=lambda result: result[0])
PY
cat >> guidance_extrapolation.py <<'PY'


def _trajectory_fit(radius, mean, covariance, coords, clouds, spacing, drift, drift_sd):
    count, length = len(coords), len(mean)
    t = np.arange(length, dtype=float)
    phase = 2 * np.pi * t / (length - 1)
    oscillation = 1.8 * np.column_stack((np.sin(phase), np.cos(phase) - 1))
    pins = np.arange(0, count, spacing)
    observed_cov = covariance[:3*count, :3*count]
    factor = cholesky(observed_cov, lower=True)
    basis = solve_triangular(factor, covariance[:3*count], lower=True).T
    conditional_cov = covariance - basis @ basis.T
    basis = basis.reshape(length, 3, -1)
    # Retain a spatially uniform sample of the silhouette.
    samples = [cloud[::max(1, round(len(cloud) / 95))] for cloud in clouds]
    frame = np.repeat(np.arange(count), [len(cloud) for cloud in samples])
    points = np.concatenate([cloud + c for cloud, c in zip(samples, coords)])
    angles = mean[:, 0] / radius
    starters = _initial_projections(samples, coords, angles, mean[:, 1:],
                                    radius, drift, pins)
    dims = 12 + 3 * count
    regularization = np.eye(dims)[6:]
    full_time = t * drift_sd
    eye = np.eye(dims)

    def paths(state, size):
        projection = state[2:6].reshape(2, 2)
        track = mean[:size] + basis[:size] @ state[12:]
        direction = _unit(track[:, 0] / radius)
        tangent = direction @ QUARTER_TURN.T
        shift = state[:2] + t[:size, None] * drift + full_time[:size, None] * state[6:8]
        shift += oscillation[:size] @ state[8:12].reshape(2, 2)
        centers = shift + track[:, 1:] @ projection.T
        tip = centers + radius * direction @ projection.T
        return projection, track, direction, tangent, centers, tip

    def position_jacobians(projection, track, direction, tangent, size):
        jac = np.zeros((size, 2, dims))
        jac[:, :, :2] = IDENTITY
        jac[:, :, 6:8] = full_time[:size, None, None] * IDENTITY
        jac[:, :, 8:10] = oscillation[:size, 0, None, None] * IDENTITY
        jac[:, :, 10:12] = oscillation[:size, 1, None, None] * IDENTITY
        jac[:, :, 12:] = projection @ basis[:size, 1:]
        jac[:, 0, 2:4] = track[:, 1:]
        jac[:, 1, 4:6] = track[:, 1:]
        tip_jac = jac.copy()
        tip_jac[:, 0, 2:4] += radius * direction
        tip_jac[:, 1, 4:6] += radius * direction
        tip_jac[:, :, 12:] += (tangent @ projection.T)[:, :, None] * basis[:size, 0, None, :]
        return jac, tip_jac

    def residuals(state, jacobian):
        projection, track, direction, tangent, centers, tip = paths(state, count)
        left, singular, right = np.linalg.svd(projection)
        if singular[-1] < .22:
            return None, None
        inverse = np.linalg.inv(projection)
        jig = (points - centers[frame]) @ inverse.T
        length_jig = np.maximum(np.linalg.norm(jig, axis=1), 1e-6)
        normal = jig / length_jig[:, None]
        gradient = normal @ inverse
        normal_scale = np.linalg.norm(gradient, axis=1)
        edge = np.sum(jig * tangent[frame], axis=1)
        edge_gradient = tangent[frame] @ inverse
        edge_scale = np.linalg.norm(edge_gradient, axis=1)
        radial = (length_jig - radius) / normal_scale
        overrun = np.maximum(edge / edge_scale - .85, 0.)
        pin_error = tip[pins] - coords[pins]
        bounds = np.array([(singular[0] - 1.) / .009,
                           min(0., singular[1] - .45) / .012])
        # Soft truncation gives tool occlusions and specular blobs little leverage.
        radial_weight = 1. / np.sqrt(1. + (radial / 1.6)**2)
        edge_weight = 1. / np.sqrt(1. + (overrun / 2.)**2)
        radial_scale = 2.05
        edge_noise = 2.8
        pin_noise = .31
        values = np.concatenate((
            radial / radial_scale, overrun / edge_noise, pin_error.ravel() / pin_noise,
            state[6:], bounds))
        weights = np.concatenate((radial_weight, edge_weight,
                                  np.ones(len(values) - 2*len(frame))))
        cost = np.sum(2 * (radial_weight**-1 - 1) * (1.6 / radial_scale)**2)
        cost += np.sum(2 * (edge_weight**-1 - 1) * (2. / edge_noise)**2)
        cost += np.sum(values[2*len(frame):]**2)
        if not jacobian:
            return cost, None

        center_jac, tip_jac = position_jacobians(projection, track, direction, tangent, count)
        point_jac = center_jac[frame].copy()
        point_jac[:, 0, 2:4] += jig
        point_jac[:, 1, 4:6] += jig
        radial_jac = -np.einsum('ni,nij->nj', gradient / normal_scale[:, None], point_jac)
        edge_jac = -np.einsum('ni,nij->nj', edge_gradient / edge_scale[:, None], point_jac)
        edge_jac[:, 12:] -= ((jig * direction[frame]).sum(axis=1) /
                             (radius * edge_scale))[:, None] * basis[frame, 0, :]
        edge_jac[overrun == 0] = 0.
        bound_jac = np.zeros((2, dims))
        bound_jac[0, 2:6] = np.outer(left[:, 0], right[0]).ravel() / .009
        if singular[1] < .45:
            bound_jac[1, 2:6] = np.outer(left[:, 1], right[1]).ravel() / .012
        jac = np.vstack((radial_jac / radial_scale, edge_jac / edge_noise,
                         tip_jac[pins].reshape(-1, dims) / pin_noise,
                         regularization, bound_jac))
        root = np.sqrt(weights)
        return cost, (jac * root[:, None], values * root)

    best = None
    for initial_cost, center, projection in starters:
        if best is not None and initial_cost > starters[0][0] + 2.0:
            break
        state = np.zeros(dims)
        state[:2] = center
        state[2:6] = projection.ravel()
        damping = .04
        for _ in range(24):
            cost, (jac, error) = residuals(state, True)
            hessian = jac.T @ jac
            gradient = jac.T @ error
            diagonal = np.maximum(hessian.diagonal(), .06)
            accepted = False
            for _ in range(7):
                step = cho_solve(cho_factor(hessian + damping * (eye * diagonal)), -gradient)
                proposal = state + step
                trial, _ = residuals(proposal, False)
                if trial is not None and trial < cost:
                    state = proposal
                    damping = max(.00015, damping * .38)
                    accepted = True
                    break
                damping *= 4.
            if not accepted or cost - trial < .002:
                break
        cost, (jac, _) = residuals(state, True)
        if best is None or cost < best[0]:
            best = cost, state, jac

    _, state, jac = best
    projection, track, direction, tangent, centers, tip = paths(state, length)
    _, tip_jac = position_jacobians(projection, track, direction, tangent, length)
    posterior = cho_factor(jac.T @ jac + eye * 1e-5)
    velocity_jac = np.diff(tip_jac[count-1:], axis=0)
    velocity_samples = velocity_jac.reshape(-1, dims)
    solved = cho_solve(posterior, velocity_samples.T).T.reshape(-1, 2, dims)
    velocity_cov = velocity_jac @ solved.transpose(0, 2, 1)
    final_jac = tip_jac[-1]
    final_cov = final_jac @ cho_solve(posterior, final_jac.T)

    # Add the calibration variation that cannot be inferred from the prefix,
    # even if the angular and contact histories were measured without error.
    track_jac = np.concatenate(((tangent @ projection.T)[:, :, None],
                                np.broadcast_to(projection, (length, 2, 2))), axis=2)
    for i in range(count, length):
        block = conditional_cov[3*(i-1):3*(i+1), 3*(i-1):3*(i+1)]
        change = np.column_stack((-track_jac[i-1], track_jac[i]))
        velocity_cov[i-count] += change @ block @ change.T
    final_cov += track_jac[-1] @ conditional_cov[-3:, -3:] @ track_jac[-1].T
    return tip, velocity_cov, final_cov


def _direction_probabilities(velocity, covariance):
    velocity = velocity / PIXELS
    covariance = covariance / PIXELS[:, None] / PIXELS
    orientation = np.arctan2(velocity[:, 0], -velocity[:, 1])
    cross = velocity @ QUARTER_TURN.T
    norm2 = np.sum(velocity**2, axis=1)
    variance = np.einsum('ni,nij,nj->n', cross, covariance, cross)
    sigma = np.clip(np.sqrt(np.maximum(variance, 0.)) / np.maximum(norm2, 1e-12), .035, 1.5)
    centers = np.arange(8) * np.pi / 4
    delta = (centers - orientation[:, None] + np.pi) % (2*np.pi) - np.pi
    probs = np.zeros_like(delta)
    for wrap in (-2*np.pi, 0., 2*np.pi):
        probs += ndtr((delta + wrap + np.pi/8) / sigma[:, None]) - ndtr(
            (delta + wrap - np.pi/8) / sigma[:, None])
    return np.column_stack((probs, np.full(len(velocity), 1e-7)))


def generate_test_guidance(obs_coords, obs_mask, n_pred, images, demos, context, lookback=10):
    """Generate one goal per future frame, along with the policy's direction prior."""
    batch = len(obs_coords)
    horizon = int(n_pred.max())
    guidance = np.zeros((batch, horizon, 2), dtype=np.float32)
    probabilities = np.full((batch, horizon, 9), 1/9, dtype=np.float32)
    with threadpool_limits(limits=1, user_api='blas'):
        for row, (coords, gray, masks, clouds) in enumerate(context['observations']):
            count = len(coords)
            future = int(n_pred[row])
            length = count + future
            radius, mean, cov = _calibration(
                demos[row, :, :length].numpy().astype(float),
                context['displacement'][row, :, :length].numpy().astype(float),
                context['probe'][row].numpy().astype(float))
            drift, drift_sd = _tissue_velocity(gray, masks, coords)
            origin = coords[0]
            tip, velocity_cov, final_cov = _trajectory_fit(
                radius, mean, cov, coords - origin, clouds, (length - 1)//8, drift, drift_sd)
            velocities = np.diff(tip[count-1:], axis=0)
            probabilities[row, :future] = _direction_probabilities(velocities, velocity_cov)
            # A small landing adjustment reflects the higher cost of ending short.
            heading = velocities[-1] / max(np.linalg.norm(velocities[-1]), 1e-6)
            landing = min(.55, .24 * np.sqrt(max(0., heading @ final_cov @ heading)))
            progress = (np.arange(1, future + 1) / future)**3
            goals = tip[count:] + origin + progress[:, None] * landing * heading
            guidance[row, :future] = np.clip(goals / PIXELS, 0., 1.)
    context['probabilities'] = torch.from_numpy(probabilities)
    context['horizons'] = n_pred
    return torch.from_numpy(guidance)
PY
cat > model.py <<'PY'
"""Batch-local observation encoding and softmax steering for the simulator."""

import numpy as np
import torch
from torch import nn

from direction_map import DIRECTION_VECTORS
from guidance_extrapolation import PIXELS, _image_features


_DIRECTIONS = DIRECTION_VECTORS.numpy().astype(float)
_SIMPLEX_RANK = np.arange(1., 10.)


def _steering_distribution(prior, heading):
    """Project calibrated direction probabilities onto the requested heading."""
    lateral = heading[:, 0, None] * _DIRECTIONS[:, 1] - heading[:, 1, None] * _DIRECTIONS[:, 0]
    lower = np.full(len(heading), -2.)
    upper = -lower
    for _ in range(25):
        multiplier = (lower + upper) / 2.
        shifted = prior - multiplier[:, None] * lateral
        ordered = np.sort(shifted, axis=1)[:, ::-1]
        thresholds = (np.cumsum(ordered, axis=1) - 1.) / _SIMPLEX_RANK
        probs = np.maximum(shifted - thresholds.max(axis=1)[:, None], 0.)
        positive = np.sum(probs * lateral, axis=1) > 0.
        lower = np.where(positive, multiplier, lower)
        upper = np.where(positive, upper, multiplier)
    return probs


class Navigator(nn.Module):
    def __init__(self):
        super().__init__()
        if torch.get_num_threads() > 2:
            torch.set_num_threads(2)

    def encode_observation(self, images, coords, obs_mask):
        observations = []
        for image, coord, mask in zip(images, coords, obs_mask):
            count = int(mask.sum())
            xy = np.rint(coord[:count].numpy() * PIXELS)
            observations.append((xy, *_image_features(image[:count].numpy())))
        return {'observations': observations, 'velocity': np.zeros((len(observations), 2))}

    def condition_on_probe(self, z_ctx, probe, displacement):
        z_ctx['probe'] = probe
        z_ctx['displacement'] = displacement
        return z_ctx

    def predict_step(self, z_ctx, current_pos, guidance_pos, step_ratio):
        horizons = z_ctx['horizons'].numpy()
        step = np.rint(step_ratio[:, 0].numpy() * horizons).astype(int)
        previous = np.where(step[:, None] > 0, z_ctx['velocity'], 0.)
        requested = (guidance_pos.numpy().astype(float) - current_pos.numpy()) * PIXELS
        speed = np.linalg.norm(requested, axis=1, keepdims=True)
        requested *= np.minimum(1., 12.98 / np.maximum(speed, 1e-12))
        change = requested - previous
        acceleration = np.linalg.norm(change, axis=1, keepdims=True)
        bounded = previous + change * np.minimum(1., 7.96 / np.maximum(acceleration, 1e-12))
        requested = np.where(step[:, None] > 0, bounded, requested)
        normalized = requested / PIXELS
        norm = np.linalg.norm(normalized, axis=1)
        heading = normalized / np.maximum(norm[:, None], 1e-12)
        prior = z_ctx['probabilities'].numpy()[np.arange(len(step)), step]
        probs = _steering_distribution(prior, heading)
        forward = np.sum((probs @ _DIRECTIONS) * heading, axis=1)
        # A large guidance update can point away from the forecast direction.
        # Adjacent compass actions provide a feasible distribution in that case.
        fallback = (forward < np.maximum(.05, norm / .0499)) & (norm > 1e-10)
        if fallback.any():
            angle = np.arctan2(heading[fallback, 0], -heading[fallback, 1]) % (2*np.pi)
            index = angle * (4 / np.pi)
            first = np.floor(index).astype(int) % 8
            second = (first + 1) % 8
            fraction = index - np.floor(index)
            a = np.sin((1. - fraction) * np.pi / 4)
            b = np.sin(fraction * np.pi / 4)
            indices = np.flatnonzero(fallback)
            probs[indices] = 0.
            probs[indices, first] = a / (a + b)
            probs[indices, second] = b / (a + b)
            forward[fallback] = np.sum((probs[indices] @ _DIRECTIONS) * heading[indices], axis=1)
        still = norm <= 1e-10
        probs[still] = 0.
        probs[still, 8] = 1.
        magnitude = np.clip(norm / np.maximum(forward, .05), 0., .05)
        z_ctx['velocity'] = requested
        return (torch.from_numpy(np.log(np.maximum(probs, 1e-8)).astype(np.float32)),
                torch.from_numpy(magnitude[:, None].astype(np.float32)))
PY
sed -i 's/samples, coords, angles, mean\[:, 1:\]/samples, coords, angles[:count], mean[:count, 1:]/' guidance_extrapolation.py
python3 - <<'PY'
p='guidance_extrapolation.py'
s=open(p).read().replace('cutoff = max(baseline + .075, baseline + .49 * (peak - baseline), -.035)','cutoff = max(baseline + .075, baseline + .57 * (peak - baseline), -.025)')
s=s.replace('        metal = (smooth > cutoff) & (luminance > 35)\n','''        metal = (smooth > cutoff) & (luminance > 35)
        bright_core = (smooth > max(cutoff, .009)) & (luminance > 35)
        if bright_core.sum() >= 50:
            near_core = cv2.dilate(bright_core.astype(np.uint8), np.ones((3, 3), np.uint8))
            metal &= near_core.astype(bool)
''')
s=s.replace('    oscillation = 1.8 *','    oscillation = 1.35 *')
s=s.replace('    def residuals(state, jacobian):','''    end_pixels = np.empty((0, 2))
    end_frames = np.empty(0, dtype=int)
    end_signs = np.empty(0)

    def find_ends(state):
        projection, track, direction, _, centers, _ = paths(state, count)
        inverse = np.linalg.inv(projection)
        ends, indices, signs = [], [], []
        for i, cloud in enumerate(clouds):
            jig = (cloud + coords[i] - centers[i]) @ inverse.T
            radial = np.abs(np.linalg.norm(jig, axis=1) - radius)
            offset = np.arctan2(jig[:, 1], jig[:, 0]) - track[i, 0] / radius
            offset = (offset + 1.5*np.pi) % (2*np.pi) - 1.5*np.pi
            good = (radial < 3.) & (offset > -np.pi - .24) & (offset < .24)
            if good.sum() < 35:
                continue
            low, high = np.quantile(offset[good], [.025, .975])
            if high - low < 2.55:
                continue
            for edge, sign, target in ((low, -1., -np.pi), (high, 1., 0.)):
                # An endpoint needs nearby arc support. Ignore detached highlights
                # and endpoints that appear to have been cut off by an occluder.
                near = good & (np.abs(offset - edge) < .055)
                behind = good & ((edge - offset) * sign > .065) & ((edge - offset) * sign < .18)
                if near.sum() < 3 or behind.sum() < 4 or abs(edge - target) > .145:
                    continue
                phi = edge + track[i, 0] / radius + sign * .024
                ends.append(centers[i] + radius * _unit(phi) @ projection.T)
                indices.append(i)
                signs.append(sign)
        return np.array(ends).reshape(-1, 2), np.array(indices, dtype=int), np.array(signs)

    def residuals(state, jacobian):''')
s=s.replace('        pin_error = tip[pins] - coords[pins]','''        pin_error = tip[pins] - coords[pins]
        end_tangent = (tangent[end_frames] @ projection.T) * end_signs[:, None]
        end_tangent /= np.maximum(np.linalg.norm(end_tangent, axis=1, keepdims=True), 1e-6)
        ends = centers[end_frames] + radius * end_signs[:, None] * direction[end_frames] @ projection.T
        end_error = np.sum((ends - end_pixels) * end_tangent, axis=1)''')
s=s.replace('            state[6:], bounds))','            end_error / .90, state[6:], bounds))')
s=s.replace('        jac = np.vstack((radial_jac / radial_scale, edge_jac / edge_noise,','''        end_jac = center_jac[end_frames] + end_signs[:, None, None] * (
            tip_jac[end_frames] - center_jac[end_frames])
        end_jac = np.einsum('ni,nij->nj', end_tangent, end_jac)
        jac = np.vstack((radial_jac / radial_scale, edge_jac / edge_noise,''')
s=s.replace('                         regularization, bound_jac))','                         end_jac / .90, regularization, bound_jac))')
s=s.replace('    best = None\n    for initial_cost, center, projection in starters:\n        if best is not None and initial_cost > starters[0][0] + 2.0:\n            break\n        state = np.zeros(dims)\n        state[:2] = center\n        state[2:6] = projection.ravel()\n        damping = .04\n        for _ in range(24):','''    def optimize(state, iterations):
        damping = .04
        for _ in range(iterations):''')
s=s.replace('        if best is None or cost < best[0]:\n            best = cost, state, jac\n\n    _, state, jac = best','''        return cost, state, jac

    best = None
    for initial_cost, center, projection in starters:
        if best is not None and initial_cost > starters[0][0] + 2.0:
            break
        state = np.zeros(dims)
        state[:2] = center
        state[2:6] = projection.ravel()
        fitted = optimize(state, 24)
        if best is None or fitted[0] < best[0]:
            best = fitted

    _, state, jac = best
    end_pixels, end_frames, end_signs = find_ends(state)
    if len(end_frames):
        _, state, jac = optimize(state, 10)''')
s=s.replace('            goals = tip[count:] + origin + progress[:, None] * landing * heading','''            goals = tip[count:] + origin + progress[:, None] * landing * heading
            cut_error = coords[-1] - (tip[count - 1] + origin)
            goals[:min(2, future)] += np.array([.48, .13])[:future, None] * np.clip(cut_error, -.5, .5)''')
open(p,'w').write(s)
PY
python3 - <<'PY'
p='guidance_extrapolation.py'
s=open(p).read().replace('keep = stats[:, cv2.CC_STAT_AREA] >= 5','''area = stats[1:, cv2.CC_STAT_AREA]
        minimum_area = np.clip(.12 * area.max(initial=0), 6, 20)
        keep = stats[:, cv2.CC_STAT_AREA] >= minimum_area''')
s=s.replace('radial_weight = 1. / np.sqrt(1. + (radial / 1.6)**2)','radial_weight = 1. / (1. + (radial / 2.0)**2)')
s=s.replace('cost = np.sum(2 * (radial_weight**-1 - 1) * (1.6 / radial_scale)**2)','cost = np.sum(np.log1p((radial / 2.)**2) * (2. / radial_scale)**2)')
open(p,'w').write(s)
PY
python3 - <<'PY'
p='model.py'
s=open(p).read()
s=s.replace('_SIMPLEX_RANK = np.arange(1., 10.)','_SIMPLEX_RANK = np.arange(1., 10.)\n_PROBABILITY_FLOOR = .0001')
s=s.replace('    lateral = heading', '    prior = (prior - _PROBABILITY_FLOOR) / (1. - 9 * _PROBABILITY_FLOOR)\n    lateral = heading')
s=s.replace('    return probs','    return probs * (1. - 9 * _PROBABILITY_FLOOR) + _PROBABILITY_FLOOR',1)
s=s.replace("return {'observations': observations, 'velocity': np.zeros((len(observations), 2))}","""return {'observations': observations, 'velocity': np.zeros((len(observations), 2)),
                'position': np.zeros((len(observations), 2))}""")
a=s.index('        requested = (guidance_pos')
b=s.index('        normalized =',a)
s=s[:a]+'''        current = current_pos.numpy().astype(float) * PIXELS
        planned = z_ctx['position']
        on_path = (step > 0) & (np.linalg.norm(current - planned, axis=1) < .0004)
        current = np.where(on_path[:, None], planned, current)
        requested = guidance_pos.numpy().astype(float) * PIXELS - current

        # Preserve enough room to brake in both axes before the image boundary.
        acceleration_limit = 7.96
        brake = acceleration_limit / np.sqrt(2.)
        room = np.stack((current, PIXELS - current))
        bounds = np.minimum(np.minimum(room, (room + brake) / 2.), (room + 3*brake) / 3.)
        requested = np.clip(requested, -bounds[0], bounds[1])
        speed = np.linalg.norm(requested, axis=1, keepdims=True)
        requested *= np.minimum(1., 12.98 / np.maximum(speed, 1e-12))
        anchor = np.clip(previous, -bounds[0], bounds[1])
        offset = anchor - previous
        change = requested - anchor
        squared = np.sum(change**2, axis=1, keepdims=True)
        cross = np.sum(change * offset, axis=1, keepdims=True)
        budget = acceleration_limit**2 - np.sum(offset**2, axis=1, keepdims=True)
        fraction = (np.sqrt(np.maximum(0., cross**2 + squared*budget)) - cross) / np.maximum(squared, 1e-20)
        bounded = anchor + change * np.clip(fraction, 0., 1.)
        requested = np.where(step[:, None] > 0, bounded, requested)
'''+s[b:]
s=s.replace("        z_ctx['velocity'] = requested","        z_ctx['velocity'] = requested\n        z_ctx['position'] = np.clip(current + requested, 0., PIXELS)")
open(p,'w').write(s)
PY
python3 - <<'PY'
p='guidance_extrapolation.py'
s=open(p).read()
s=s.replace('        clouds.append(np.column_stack((x, y)).astype(float) - 64.)','''        cloud = np.column_stack((x, y)).astype(float)
        if len(cloud) >= 32:
            # A normal-direction ridge fit estimates the shank center below pixel
            # resolution and reduces the influence of the rendered line width.
            response = cv2.GaussianBlur(smooth, (5, 5), .85)
            xx = cv2.Sobel(response, cv2.CV_32F, 2, 0)[y, x] / 4
            yy = cv2.Sobel(response, cv2.CV_32F, 0, 2)[y, x] / 4
            xy = cv2.Sobel(response, cv2.CV_32F, 1, 1)[y, x] / 4
            normal = _unit(.5 * np.arctan2(-2 * xy, yy - xx))
            curvature = (xx + yy - np.hypot(xx - yy, 2 * xy)) / 2
            slope = np.column_stack((cv2.Sobel(response, cv2.CV_32F, 1, 0)[y, x],
                                     cv2.Sobel(response, cv2.CV_32F, 0, 1)[y, x])) / 8
            offset = -np.sum(slope * normal, axis=1) / np.minimum(curvature, -1e-5)
            ridge = (np.abs(offset) < .67) & (curvature < -.006)
            if ridge.sum() >= 28:
                cloud = cloud[ridge] + offset[ridge, None] * normal[ridge]
        clouds.append(cloud - 64.)''')
s=s.replace('        radial_scale = 2.05','        radial_scale = 1.45')
s=s.replace('sign * .024','sign * .054')
open(p,'w').write(s)
PY
python3 - <<'PY'
p='guidance_extrapolation.py'
s=open(p).read()
a=s.index('    # The centers of the two rest windows')
b=s.index('    change -=',a)
s=s[:a]+'''    clock = np.linspace(-1., 1., 21)
    plateau = (np.abs(clock) <= .31).astype(float)
    design = np.stack((np.ones(21), clock, plateau), axis=-1)
    readings = probe.transpose(0, 2, 1)
    drift = (np.median(readings[..., 14:], axis=-1) -
             np.median(readings[..., :7], axis=-1)) / 1.4
    detrended = readings - drift[..., None] * clock
    offset = np.median(detrended[..., plateau == 0], axis=-1)
    change = np.median(detrended[..., 7:14], axis=-1) - offset
    parameters = np.stack((offset, drift, change), axis=-1)
    for _ in range(4):
        residual = readings - parameters @ design.T
        noise = 1.4826 * np.median(np.abs(residual), axis=-1)
        cutoff = np.maximum(.045, 1.55 * noise)[..., None]
        weights = 1. / (1. + (residual / cutoff)**2)
        weighted = design.T * weights[..., None, :]
        parameters = np.linalg.solve(weighted @ design, weighted @ readings[..., None])[..., 0]
    change = parameters[..., 2].copy()
'''+s[b:]
open(p,'w').write(s)
PY
python3 - <<'PY'
p='guidance_extrapolation.py'
s=open(p).read()
s=s.replace('''        bounds = np.array([(singular[0] - 1.) / .009,
                           min(0., singular[1] - .45) / .012])''','''        sine = state[8:10]
        cosine = state[10:12]
        amplitude = np.linalg.norm(state[8:12])
        # Oscillation is along a fixed axis. A soft constraint accommodates
        # residual registration error without making the phase fit singular.
        axis_error = .70 * (sine[0] * cosine[1] - sine[1] * cosine[0])
        excess = max(0., amplitude - 4. / 1.35)
        bounds = np.array([(singular[0] - 1.) / .009,
                           min(0., singular[1] - .45) / .012,
                           axis_error, 3. * excess])''')
s=s.replace('''        bound_jac = np.zeros((2, dims))''','''        bound_jac = np.zeros((4, dims))''')
s=s.replace('''        end_jac = center_jac[end_frames]''','''        bound_jac[2, 8:12] = .70 * np.array([cosine[1], -cosine[0], -sine[1], sine[0]])
        if excess > 0.:
            bound_jac[3, 8:12] = 3. * state[8:12] / amplitude
        end_jac = center_jac[end_frames]''')
open(p,'w').write(s)
PY
python3 - <<'PY'
p='model.py'
s=open(p).read().replace('import numpy as np','import cv2\nimport numpy as np').replace('        super().__init__()\n','        super().__init__()\n        cv2.setNumThreads(1)\n')
open(p,'w').write(s)
PY
