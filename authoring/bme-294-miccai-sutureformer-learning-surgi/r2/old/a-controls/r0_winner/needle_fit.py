"""Image measurements and a projected half-circle model for one stroke."""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import least_squares
from skimage.graph import MCP_Geometric


PIXELS = np.array([1263., 901.])


@dataclass
class Frame:
    texture: np.ndarray
    clean: np.ndarray
    edges: np.ndarray
    seeds: list


def measure_frame(image, offset, radius):
    red, green, blue = image[:3]
    valid = image[:3].max(axis=0) > 0
    metal = cv2.GaussianBlur(blue - 0.65 * red, (3, 3), 0.55)
    y, x = np.ogrid[-64:64, -64:64]
    near = valid & (x*x + y*y < (2*radius+6)**2)
    if not near.any():
        return Frame(red.copy(), valid, np.empty((0, 2)), [])
    baseline, upper = np.quantile(metal[near], [0.50, 0.992])
    threshold = baseline + max(0.065, 0.46 * (upper - baseline))
    foreground = (metal > threshold) & valid
    joined = cv2.morphologyEx(foreground.astype('uint8'), cv2.MORPH_CLOSE,
                              np.ones((3, 3), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(joined)
    edges, seeds = [], []
    for label in range(1, count):
        if stats[label, cv2.CC_STAT_AREA] < 12:
            continue
        yy, xx = np.where(labels == label)
        xy = np.column_stack((xx, yy))
        nearest = np.argmin(np.sum((xy - 64)**2, axis=1))
        if np.linalg.norm(xy[nearest] - 64) > 2*radius + 3:
            continue
        for dy, dx in ((0, 1), (1, 0)):
            for sign in (1, -1):
                ny = np.clip(yy+sign*dy, 0, 127)
                nx = np.clip(xx+sign*dx, 0, 127)
                crossing = (foreground[yy, xx] & ~foreground[ny, nx] & valid[ny, nx])
                a, b = metal[yy[crossing], xx[crossing]], metal[ny[crossing], nx[crossing]]
                if len(a):
                    fraction = (a-threshold) / (a-b)
                    grid = xy[crossing] + fraction[:, None]*np.array([dx, dy])*sign
                    edges.append(grid - 64 + offset)
        if np.linalg.norm(xy[nearest] - 64) <= 10 and len(xy) >= 45:
            left, top, width, height = stats[label, :4]
            region = labels[top:top+height, left:left+width] == label
            start = tuple(xy[nearest, ::-1] - [top, left])
            distance, _ = MCP_Geometric(np.where(region, 1., np.inf)).find_costs([start])
            reached = distance[np.isfinite(distance)]
            if not reached.size or reached.max() < radius:
                continue
            tail = xy[(distance[yy-top, xx-left] >= reached.max()-3.5)
                      & np.isfinite(distance[yy-top, xx-left])].mean(axis=0)
            first = (64-tail)/2
            center = 64-first
            length = np.linalg.norm(first)
            if length < 0.36*radius:
                continue
            unit = first/length
            normal = np.array([-unit[1], unit[0]])
            along = (xy-center) @ unit / length
            across = (xy-center) @ normal
            if np.median(across) > 0:
                across, normal = -across, -normal
            across /= radius
            design = np.column_stack((along*across, across**2))
            fit = np.linalg.lstsq(design, 1-along**2, rcond=None)[0]
            shear = -fit[0]/2
            height_ratio = 1/np.sqrt(max(fit[1]-shear**2, 0.8))
            second = shear*height_ratio*length*unit + height_ratio*radius*normal
            seeds.append(np.column_stack((first, second)))
    clean = valid & ~cv2.dilate(foreground.astype('uint8'), np.ones((7, 7), np.uint8)).astype(bool)
    texture = np.ascontiguousarray(0.7 * red + 0.3 * green - 0.25 * blue)
    return Frame(texture, clean, np.concatenate(edges) if edges else np.empty((0, 2)), seeds)


def register_tissue(frames, offsets):
    """Register clean texture patches over the longest available baselines."""
    last = len(frames)-1
    if last < 2:
        return np.zeros(2), 0.65
    pairs = [(0, last), (0, (last+1)//2), (last//2, last)]
    votes, weights = [], []
    for i, j in pairs:
        dt = j-i
        first, second = frames[i], frames[j]
        shift = np.rint(offsets[j]-offsets[i]).astype(int)
        reach = 2*dt+2
        for y in range(15, 114, 19):
            for x in range(15, 114, 19):
                r = 8
                patch = first.texture[y-r:y+r+1, x-r:x+r+1]
                if not first.clean[y-r:y+r+1, x-r:x+r+1].all() or patch.std() < 0.004:
                    continue
                cx, cy = np.array([x,y])-shift
                x0, x1 = max(r, cx-reach), min(127-r, cx+reach)
                y0, y1 = max(r, cy-reach), min(127-r, cy+reach)
                if x1-x0 < 2 or y1-y0 < 2:
                    continue
                search = second.texture[y0-r:y1+r+1, x0-r:x1+r+1]
                scores = cv2.matchTemplate(search, patch, cv2.TM_CCOEFF_NORMED)
                valid = cv2.boxFilter(second.clean.astype(np.uint8), cv2.CV_32F,
                                      (2*r+1, 2*r+1))[y0:y1+1, x0:x1+1]
                scores[valid < 0.99] = -1
                _, score, _, (mx, my) = cv2.minMaxLoc(scores)
                if score < 0.55 or not (0 < mx < x1-x0 and 0 < my < y1-y0):
                    continue
                d = np.zeros(2)
                for axis, neighbors in enumerate((scores[my, mx-1:mx+2], scores[my-1:my+2, mx])):
                    a, b, c = neighbors
                    if min(a,c) > -0.99 and 2*b-a-c > 1e-5:
                        d[axis] = np.clip(0.5*(c-a)/(2*b-a-c), -0.5, 0.5)
                velocity = (np.array([x0+mx-cx, y0+my-cy])+d)/dt
                if np.linalg.norm(velocity) < 2.3:
                    votes.append(velocity)
                    weights.append(dt**2 * max(score-0.5, 0)**4)
    if len(votes) < 3:
        return np.zeros(2), 0.65
    votes, weights = np.array(votes), np.array(weights)
    distances = np.linalg.norm(votes[:, None]-votes[None, :], axis=-1)
    center = votes[np.argmax(np.exp(-0.5*(distances/0.12)**2) @ weights)]
    distance = np.linalg.norm(votes-center, axis=1)
    weights *= np.exp(-0.5*(distance/0.13)**2)
    center = np.average(votes, axis=0, weights=weights)
    scatter = np.sqrt(np.average(np.sum((votes-center)**2, axis=1), weights=weights))
    error = max(0.022, 0.20*scatter + 0.07/np.sqrt(np.sum(distance < 0.15)))
    return center, min(error, 0.20)


def calibration(demos):
    """Estimate the jig radius and a low-rank distribution over angle programs."""
    radius = np.median(np.linalg.norm(demos, axis=-1))
    phase = np.unwrap(np.arctan2(demos[..., 1], demos[..., 0]), axis=1)
    phase -= phase[:, :1]
    nominal = phase.mean(axis=0)
    time = np.linspace(0, 1, phase.shape[1])
    smooth = gaussian_filter1d(phase-nominal, 0.9, axis=1, mode='nearest')
    smooth -= smooth[:, :1]
    covariance = smooth.T @ smooth / max(1, len(phase)-1)
    # Leave room for a load response shared by few or none of the repetitions.
    covariance += np.outer(nominal, nominal)*0.019**2
    distance = np.abs(time[:, None]-time)
    kernel = 0.024**2 * (1+distance/0.18)*np.exp(-distance/0.18)
    covariance += kernel - kernel[:, :1] - kernel[:1, :] + kernel[0, 0]
    eig, vec = np.linalg.eigh(covariance)
    basis = vec[:, -9:] * np.sqrt(np.maximum(eig[-9:], 0))
    return radius, nominal, basis


def circle(angle):
    return np.stack((np.cos(angle), np.sin(angle)), axis=-1)


def closest_arc(points, center, matrix, tip_angle):
    relative = points-center
    intrinsic = relative @ np.linalg.pinv(matrix).T
    angle = np.arctan2(intrinsic[:, 1], intrinsic[:, 0])
    for _ in range(4):
        unit = circle(angle)
        arm = unit @ matrix.T
        tangent = np.column_stack((-unit[:, 1], unit[:, 0])) @ matrix.T
        difference = arm-relative
        slope = np.sum(tangent*tangent-difference*arm, axis=1)
        update = np.sum(difference*tangent, axis=1) / np.maximum(slope, 5.)
        angle -= np.clip(update, -0.35, 0.35)
    delta = (angle-tip_angle+np.pi) % (2*np.pi)-np.pi
    angles = np.stack((tip_angle+delta, tip_angle, tip_angle-np.pi), axis=1)
    unit = circle(angles)
    difference = unit @ matrix.T-relative[:, None, :]
    squared = np.sum(difference**2, axis=2)
    squared[delta > 0, 0] = np.inf
    choice = np.argmin(squared, axis=1)
    index = np.arange(len(points))
    return unit[index, choice], difference[index, choice], (choice != 0)


class Stroke:
    """Joint fit to shank silhouettes, annotation pins and calibration priors."""

    def __init__(self, frames, offsets, radius, nominal, basis, velocity, velocity_error):
        self.n = len(frames)
        self.length = len(nominal)
        self.radius = radius
        self.nominal = nominal
        self.basis = basis
        self.velocity = velocity*(self.length-1)
        self.velocity_error = velocity_error*(self.length-1)
        time = np.linspace(0, 1, self.length)
        angle = 2*np.pi*time
        self.translation = np.column_stack((np.ones(len(time)), time,
                                            np.sin(angle), np.cos(angle)-1))
        self.spacing = (self.length-1)//8
        self.pins = np.arange(0, self.n, self.spacing)
        self.offsets = offsets
        self.edge_frame = np.repeat(np.arange(self.n), [len(f.edges) for f in frames])
        self.points = np.concatenate([f.edges for f in frames])
        self.phase_end = 12+basis.shape[1]
        self.size = self.phase_end+1+self.n
        self.cached_params = None
        self.refine = False
        self.best_seed = self.initialize(frames)

    def initialize(self, frames):
        candidates = []
        for i, frame in enumerate(frames):
            a, b = circle(self.nominal[i])
            for seed in frame.seeds:
                matrix = seed @ np.array([[a,b], [-b,a]])
                u, scales, v = np.linalg.svd(matrix)
                scales = np.clip(scales, [0.89*self.radius, 0.43*self.radius], self.radius)
                candidates.append((u*scales) @ v)
        phase = circle(self.nominal[self.pins])
        target = self.offsets[self.pins]-self.translation[self.pins, 1:2]*self.velocity
        # The early pins can also initialize the fit when the tail is occluded.
        direct = np.linalg.lstsq(np.column_stack((np.ones(len(phase)), phase)), target,
                                 rcond=None)[0][1:].T
        u, scales, v = np.linalg.svd(direct)
        for sign in (1, -1):
            candidates.append((u*np.array([self.radius, sign*np.clip(scales[1],
                               0.53*self.radius, self.radius)])) @ v)

        sampled_frame = self.edge_frame[::4]
        sampled = self.points[::4]
        arm = circle(self.nominal[sampled_frame, None]-np.linspace(0, np.pi, 32))
        best_score = np.inf
        best = None
        for matrix in candidates:
            params = np.zeros(self.size)
            params[2:4] = self.velocity
            params[8:12] = matrix.ravel()
            params[self.phase_end] = 1.6
            delta = target-phase @ matrix.T
            fit = np.linalg.lstsq(np.vstack((self.translation[self.pins][:, [0,2,3]],
                                           [[0., 0.9, 0.], [0., 0., 0.9]])),
                                  np.vstack((delta, np.zeros((2, 2)))), rcond=None)[0]
            params[np.r_[0:2,4:8]] = fit.ravel()
            center = self.translation @ params[:8].reshape(4, 2)
            pin_error = center[self.pins]+phase @ matrix.T-self.offsets[self.pins]
            if len(sampled):
                diff = arm @ matrix.T + center[sampled_frame, None] - sampled[:, None]
                distance = np.sqrt(np.min(np.sum(diff**2, axis=2), axis=1))
                edge_score = np.mean(np.log1p(((distance-1.6)/1.2)**2))
            else:
                edge_score = 0.
            score = edge_score + 0.035*np.mean(pin_error**2) + 0.015*np.sum(fit[1:]**2)
            if score < best_score:
                best, best_score = params, score
        return best

    def trajectory(self, params):
        matrix = params[8:12].reshape(2, 2)
        angle = self.nominal+self.basis @ params[12:self.phase_end]
        unit = circle(angle)
        position = self.translation @ params[:8].reshape(4,2) + unit @ matrix.T
        jac = self.position_jacobian(np.arange(self.length), unit, matrix)
        return position, jac

    def position_jacobian(self, frame, unit, matrix):
        jac = np.zeros((len(frame), 2, self.size))
        jac[:, 0, :8:2] = self.translation[frame]
        jac[:, 1, 1:8:2] = self.translation[frame]
        jac[:, 0, 8:10] = unit
        jac[:, 1, 10:12] = unit
        tangent = np.column_stack((-unit[:,1], unit[:,0])) @ matrix.T
        jac[:, :, 12:self.phase_end] = tangent[:, :, None]*self.basis[frame, None, :]
        return jac

    def residual(self, params):
        if self.cached_params is not None and np.array_equal(params, self.cached_params):
            return self.cached_residual
        matrix = params[8:12].reshape(2,2)
        angle = self.nominal+self.basis @ params[12:self.phase_end]
        center = self.translation @ params[:8].reshape(4,2)
        trajectory, trajectory_jac = self.trajectory(params)
        frame = self.edge_frame
        unit, delta, endpoint = closest_arc(self.points, center[frame], matrix, angle[frame])
        distance = np.linalg.norm(delta, axis=1)
        jac = self.position_jacobian(frame, unit, matrix)
        jac[:, :, 12:self.phase_end] *= endpoint[:, None, None]
        edge_jac = np.einsum('nij,ni->nj', jac, delta/np.maximum(1e-8, distance[:, None]))
        edge_jac[:, self.phase_end] = -1
        edge_jac[np.arange(len(frame)), self.phase_end+1+frame] = -1
        edge_error = distance-params[self.phase_end]-params[self.phase_end+1+frame]
        # Softly downweight occluders and isolated reflections.
        scale = 0.85
        weight = 1/np.sqrt(1+(edge_error/scale)**2)
        if self.refine:
            residuals = [edge_error*weight/0.58]
            gradients = [edge_jac*(weight**3/0.58)[:, None]]
        else:
            residuals = [scale*np.arcsinh(edge_error/scale)/0.66]
            gradients = [edge_jac*(weight/0.66)[:, None]]

        pin_error = trajectory[self.pins]-self.offsets[self.pins]
        excess = np.maximum(np.abs(pin_error)-0.43, 0)
        residuals.append((pin_error/0.48 + np.sign(pin_error)*excess/0.19).ravel())
        gradients.append((trajectory_jac[self.pins] *
                          (1/0.48+(excess>0)/0.19)[:, :, None]).reshape(-1,self.size))

        identity = np.eye(self.size)
        prior = params.copy()
        prior[2:4] -= self.velocity
        prior[self.phase_end] -= 1.6
        sigma = np.r_[np.full(2, 120.), np.full(2, self.velocity_error),
                      np.full(4, 1.65), np.full(4, 100.),
                      np.ones(self.phase_end-12), 0.75, np.full(self.n, 0.48)]
        residuals.append(prior/sigma)
        gradients.append(identity/sigma[:, None])

        u, singular, v = np.linalg.svd(matrix)
        limits = np.array([self.radius, np.clip(singular[1], 0.45*self.radius, self.radius)])
        scales = np.array([0.45 if singular[0] > self.radius else 0.85, 0.40])
        size_jac = np.zeros((2, self.size))
        size_jac[:, 8:12] = np.einsum('ij,jk->jik', u, v).reshape(2,4)
        size_jac[1] *= singular[1] != limits[1]
        residuals.append((singular-limits)/scales)
        gradients.append(size_jac/scales[:, None])

        # Both harmonics describe excursions along the same tissue-relative axis.
        harmonics = params[4:8].reshape(2,2)
        u, singular, v = np.linalg.svd(harmonics)
        motion_jac = np.zeros((2, self.size))
        motion_jac[:, 4:8] = np.einsum('ij,jk->jik', u, v).reshape(2,4)
        motion_jac[0] *= singular[0] > 4.
        residuals.append(np.array([max(0, singular[0]-4.), singular[1]])/0.27)
        gradients.append(motion_jac/0.27)
        self.cached_params = params.copy()
        self.cached_residual = np.concatenate(residuals), np.concatenate(gradients)
        return self.cached_residual

    def forecast(self):
        fitted = least_squares(lambda p: self.residual(p)[0], self.best_seed,
                               jac=lambda p: self.residual(p)[1], max_nfev=38,
                               x_scale='jac', ftol=0.0006)
        self.refine = True
        self.cached_params = None
        fitted = least_squares(lambda p: self.residual(p)[0], fitted.x,
                               jac=lambda p: self.residual(p)[1], max_nfev=15,
                               x_scale='jac', ftol=0.0007)
        position, jac = self.trajectory(fitted.x)
        uncertainty = np.linalg.pinv(fitted.jac.T @ fitted.jac, hermitian=True)
        velocity_jac = np.diff(jac, axis=0)[self.n-1:]
        covariance = velocity_jac @ uncertainty @ np.swapaxes(velocity_jac, 1, 2)
        return position[self.n:], np.diff(position, axis=0)[self.n-1:], covariance
