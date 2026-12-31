"""Numerical forward model and subtraction-background estimation."""

from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy import ndimage
from scipy.linalg import solve
from scipy.optimize import least_squares


@dataclass
class Acquisition:
    uv: np.ndarray
    axial: np.ndarray
    radial: np.ndarray
    interpolation: np.ndarray
    footprint: np.ndarray
    background_basis: np.ndarray


@njit
def frame_geometry(uv, axial, radial, branch, radius, shift, side):
    """Tabulate the Gaussian and its geometric derivatives on detector pixels."""
    n = len(uv)
    counts = np.zeros(side * side, np.int64)
    indices = np.empty((side * side, n), np.int32)
    values = np.empty((side * side, n, 4))
    for i in range(n):
        r = radius[branch[i]]
        a = axial[i, 0, 0] + r*r*radial[i, 0, 0]
        b = axial[i, 0, 1] + r*r*radial[i, 0, 1]
        c = axial[i, 1, 1] + r*r*radial[i, 1, 1]
        inv_det = 1.0 / (a*c-b*b)
        x0 = uv[i, 0] + shift[0]
        y0 = uv[i, 1] + shift[1]
        rx = 5.0 * np.sqrt(a)
        ry = 5.0 * np.sqrt(c)
        for y in range(max(0, int(np.ceil(y0-ry))), min(side, int(y0+ry)+1)):
            dy = y-y0
            for x in range(max(0, int(np.ceil(x0-rx))), min(side, int(x0+rx)+1)):
                dx = x-x0
                u = (c*dx-b*dy)*inv_det
                v = (a*dy-b*dx)*inv_det
                q = dx*u+dy*v
                if q > 25.0:
                    continue
                g = np.exp(-0.5*q)
                pixel = y*side+x
                slot = counts[pixel]
                counts[pixel] += 1
                indices[pixel, slot] = i
                values[pixel, slot, 0] = g
                values[pixel, slot, 1] = g * r * (
                    radial[i, 0, 0]*u*u + 2.0*radial[i, 0, 1]*u*v + radial[i, 1, 1]*v*v
                )
                values[pixel, slot, 2] = g*u
                values[pixel, slot, 3] = g*v
    return counts, indices, values


@njit
def scaffold_image(uv, axial, radial, branch, side):
    counts, indices, values = frame_geometry(
        uv, axial, radial, branch, np.ones(branch[-1]+1), np.zeros(2), side
    )
    footprint = np.zeros(side*side)
    for pixel in range(side*side):
        for slot in range(counts[pixel]):
            footprint[pixel] = max(footprint[pixel], values[pixel, slot, 0])
    return footprint.reshape(side, side)


@njit
def frame_equations(uv, axial, radial, branch, radius, shift, opacity,
                    observation, noise, robust_scale, statistical_weight, side):
    counts, indices, values = frame_geometry(uv, axial, radial, branch, radius, shift, side)
    n = len(branch)
    m = n + len(radius) + 2
    normal = np.zeros((m, m))
    gradient = np.zeros(m)
    prediction = np.zeros(side*side)
    jac = np.empty(m)
    cols = np.empty(m, np.int64)
    branch_slot = np.full(len(radius), -1, np.int64)
    for pixel in range(side*side):
        count = counts[pixel]
        if count == 0:
            continue
        transmittance = 1.0
        for slot in range(count):
            i = indices[pixel, slot]
            transmittance *= 1.0 - values[pixel, slot, 0]*opacity[i]
        prediction[pixel] = 1.0-transmittance
        residual = observation[pixel]-prediction[pixel]
        threshold = noise * robust_scale
        robust_weight = min(1.0, threshold / max(abs(residual), 1e-12))
        weight = statistical_weight * robust_weight
        used = count
        shift_x = 0.0
        shift_y = 0.0
        for slot in range(count):
            i = indices[pixel, slot]
            g = values[pixel, slot, 0]
            # At unit coverage, the product of all other factors still exists.
            factor = 1.0-opacity[i]*g
            if abs(factor) > 1e-12:
                other = transmittance/factor
            else:
                other = 1.0
                for j in range(count):
                    if j != slot:
                        other *= 1.0-opacity[indices[pixel, j]]*values[pixel, j, 0]
            cols[slot] = i
            jac[slot] = other*g
            geometry_weight = other*opacity[i]
            b = branch[i]
            if branch_slot[b] == -1:
                branch_slot[b] = used
                cols[used] = n+b
                jac[used] = 0.0
                used += 1
            jac[branch_slot[b]] += geometry_weight*values[pixel, slot, 1]
            shift_x += geometry_weight*values[pixel, slot, 2]
            shift_y += geometry_weight*values[pixel, slot, 3]
        for slot in range(count, used):
            branch_slot[cols[slot]-n] = -1
        cols[used] = m-2
        cols[used+1] = m-1
        jac[used] = shift_x
        jac[used+1] = shift_y
        used += 2
        for j in range(used):
            col = cols[j]
            weighted_derivative = weight*jac[j]
            gradient[col] += weighted_derivative*residual
            for i in range(j+1):
                normal[col, cols[i]] += weighted_derivative*jac[i]
    # Branch columns are added in primitive order, so all column indices
    # at a pixel are in ascending order.
    for j in range(m):
        for i in range(j):
            normal[i, j] = normal[j, i]
    return normal, gradient, prediction


def background_basis(side):
    """Smooth detector fields over the full detector."""
    coordinate = (np.arange(side) + 0.5) / side
    modes = np.cos(np.pi * coordinate[:, None] * np.arange(7))
    return np.column_stack([
        np.outer(modes[:, y], modes[:, x]).ravel()
        for y in range(7) for x in range(7) if x*x + y*y <= 42
    ])


def initial_shift(image, footprint, noise):
    """Coarse translation from high-pass vessel evidence."""
    signal = image-ndimage.gaussian_filter(image, 2.0)
    signal = np.arcsinh(signal / max(2*noise, 0.012))
    template = footprint - ndimage.gaussian_filter(footprint, 2.0)
    scores = np.empty((5, 5))
    padded = np.pad(template, 2)
    side = image.shape[0]
    for row in range(-2, 3):
        for col in range(-2, 3):
            y, x = 2-row, 2-col
            aligned = padded[y:y+side, x:x+side]
            scores[row+2, col+2] = np.sum(signal*aligned)
    row, col = np.unravel_index(np.argmax(scores), scores.shape)
    return np.array([col-2, row-2], dtype=np.float64)


@njit(fastmath=True)
def line_candidates(x, y, residual, cosines, sines, bins, offset):
    """Signed line integrals of the residual, with a variance normalization."""
    kernel = np.exp(-0.5*(np.arange(321)/128.)**2)
    best_score = 0.0
    best_angle = 0
    best_bin = 0
    for angle in range(len(cosines)):
        accum = np.zeros(bins)
        norm = np.zeros(bins)
        for j in range(len(x)):
            coord = x[j]*cosines[angle]+y[j]*sines[angle]+offset
            midpoint = int(np.floor(coord+0.5))
            for i in range(midpoint-2, midpoint+3):
                g = kernel[int(abs(i-coord)*128.0+0.5)]
                accum[i] += g * residual[j]
                norm[i] += g*g
        for i in range(bins):
            if norm[i] < 12.0:
                continue
            score = abs(accum[i])/np.sqrt(norm[i])
            if score > best_score:
                best_score = score
                best_angle = angle
                best_bin = i
    return best_score, best_angle, best_bin-offset


def estimate_background(image, basis, footprint):
    side = image.shape[0]
    yy, xx = np.indices(image.shape, dtype=np.float64) - (side-1)/2
    # Ignore the vessel core even when the initial translation is unknown.
    exclusion = ndimage.maximum_filter(footprint, size=7)
    mask = exclusion.ravel() < 0.20
    if np.count_nonzero(mask) < max(2*basis.shape[1], image.size//5):
        mask = exclusion.ravel() <= np.quantile(exclusion, 0.35)
    x, y = xx.ravel()[mask], yy.ravel()[mask]
    raw = image.ravel()[mask]
    design = basis[mask]
    ridge = 0.7*np.eye(basis.shape[1])
    ridge[0, 0] = 1e-6
    smooth = image - ndimage.median_filter(image, size=3)
    highpass = smooth.ravel()[mask]
    sigma = max(0.0015, 1.4826*np.median(np.abs(highpass-np.median(highpass))))
    lines = np.zeros(image.size)
    weight = np.ones_like(raw)
    for _ in range(4):
        coeff = solve(design.T @ (weight[:, None]*design)+ridge,
                      design.T @ (weight*raw), assume_a='pos', check_finite=False)
        residual = raw-design@coeff
        weight = np.minimum(1.0, 2.4*sigma/np.maximum(np.abs(residual), 1e-12))

    if len(raw) >= 180:
        angles = np.arange(90)*np.pi/90
        cosines, sines = np.cos(angles), np.sin(angles)
        offset = int(np.ceil(side/np.sqrt(2)))+4
        for _ in range(4):
            score, angle_index, intercept = line_candidates(
                x, y, residual, cosines, sines, 2*offset+1, offset
            )
            if score < 6.0*sigma:
                break
            angle = angles[angle_index]
            distance = x*np.cos(angle)+y*np.sin(angle)-intercept
            template = np.exp(-0.5*distance**2)
            amplitude = np.dot(residual, template)/np.dot(template, template)

            def error(params):
                theta, center, log_width, strength = params
                distance = x*np.cos(theta)+y*np.sin(theta)-center
                return strength*np.exp(-0.5*(distance/np.exp(log_width))**2)-residual

            result = least_squares(
                error, [angle, intercept, 0.0, amplitude],
                bounds=([angle-.09, intercept-2.0, np.log(.45), -np.inf],
                        [angle+.09, intercept+2.0, np.log(3.0), np.inf]),
                loss='soft_l1', f_scale=2*sigma, max_nfev=12,
            )
            theta, center, log_width, strength = result.x
            distance = xx.ravel()*np.cos(theta)+yy.ravel()*np.sin(theta)-center
            lines += strength*np.exp(-0.5*(distance/np.exp(log_width))**2)
            target = raw-lines[mask]
            for _ in range(2):
                weight = np.minimum(1.0, 2.8*sigma/np.maximum(np.abs(target-design@coeff), 1e-12))
                coeff = solve(design.T@(weight[:, None]*design)+ridge,
                              design.T@(weight*target), assume_a='pos', check_finite=False)
            residual = target-design@coeff
    noise = max(0.0015, 1.4826*np.median(np.abs(residual-np.median(residual))))
    return basis@coeff+lines, noise
