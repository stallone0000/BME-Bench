"""Modified component processing for cardiac frames. See NOTICE."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from scipy import ndimage
from scipy.stats import beta

LabelId = int
PriorParams = Sequence[Sequence[float]]

_TARGET_ALIASES = {
    "arota": "aorta",
    "aortic": "aorta",
    "inferior vena cava": "postcava",
    "vena cava": "postcava",
    "gall bladder": "gallbladder",
    "right heart ventricle": "right ventricle",
    "left heart ventricle": "left ventricle",
    "myocardium": "myocardium",
    "prostate uterus": "prostate/uterus",
    "prostate or uterus": "prostate/uterus",
    "non enhancing tumor core": "tumor core",
    "non enhancing tumor": "non-enhancing tumor",
    "enhancing tissue": "enhancing tumor",
    "enhancing tumour": "enhancing tumor",
}


class ComponentError(ValueError):
    pass


def _clean_name(name: Any) -> str:
    value = str(name).lower()
    value = "".join(ch if ch.isalnum() or ch in "/ " else " " for ch in value)
    value = " ".join(value.split())
    return value


def normalize_target_name(name: Any) -> str:
    cleaned = _clean_name(name)
    return _TARGET_ALIASES.get(cleaned, cleaned)


def load_priors(path: Union[str, Path]) -> Dict[str, Dict[str, PriorParams]]:
    raw = Path(path).read_text(encoding="utf-8")
    try:
        priors = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ComponentError(f"{path} is not valid JSON: {exc}") from exc
    if not isinstance(priors, dict):
        raise ComponentError("target prior JSON must be an object")
    for modality, targets in priors.items():
        if not isinstance(targets, dict):
            raise ComponentError(f"prior modality {modality!r} must map to target names")
        for target, params in targets.items():
            if not isinstance(params, list) or len(params) != 4:
                raise ComponentError(f"prior {modality}/{target} must contain 4 Beta pairs")
            for pair in params:
                if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                    raise ComponentError(f"invalid Beta pair in prior {modality}/{target}")
                try:
                    alpha, beta_value = map(float, pair)
                except (TypeError, ValueError) as exc:
                    raise ComponentError(
                        f"invalid Beta pair in prior {modality}/{target}"
                    ) from exc
                if (
                    not np.isfinite(alpha)
                    or not np.isfinite(beta_value)
                    or alpha <= 0
                    or beta_value <= 0
                ):
                    raise ComponentError(f"invalid Beta pair in prior {modality}/{target}")
    return priors


def _normalize_image(image: Any) -> np.ndarray:
    arr = np.asarray(image)
    if arr.ndim == 3:
        rgb = np.stack([arr.astype(float)] * 3, axis=-1)
    elif arr.ndim == 4 and arr.shape[-1] == 3:
        rgb = arr.astype(float)
    else:
        raise ComponentError(f"image must be (D,H,W) or (D,H,W,3), got shape {arr.shape}")

    if np.issubdtype(arr.dtype, np.integer):
        rgb /= 256.0
    else:
        maximum = float(np.nanmax(rgb))
        if maximum <= 1.0001:
            pass
        elif maximum <= 255.0001:
            rgb /= 256.0
        else:
            raise ComponentError(
                "image values must be in [0, 1] or [0, 255]. Convert original "
                "HU/intensity NIfTI files to the display uint8 image space "
                "before applying priors."
            )
    return np.clip(rgb, 0.0, 1.0)


def _component_structure(ndim: int) -> np.ndarray:
    return np.ones((3,) * ndim, dtype=bool)


class ComponentRefiner:
    def __init__(
        self,
        priors: Mapping[str, Mapping[str, PriorParams]],
        modality: str,
        *,
        threshold_sigma: float = 2.0,
        min_voxels: int = 1,
    ) -> None:
        if modality not in priors:
            raise ComponentError(
                f"modality {modality!r} is absent from target priors; "
                f"known modalities: {sorted(priors)}"
            )
        if not np.isfinite(threshold_sigma) or threshold_sigma < 0:
            raise ComponentError("threshold_sigma must be finite and non-negative")
        if min_voxels < 1:
            raise ComponentError("min_voxels must be at least 1")
        self.priors = priors
        self.modality = modality
        self.modality_priors = priors[modality]
        self.threshold_sigma = float(threshold_sigma)
        self.min_voxels = int(min_voxels)

    @classmethod
    def from_file(
        cls,
        priors_path: Union[str, Path],
        modality: str,
        **kwargs: Any,
    ) -> "ComponentRefiner":
        return cls(load_priors(priors_path), modality, **kwargs)

    def resolve_prior(self, target_name: Any) -> Optional[Tuple[str, PriorParams]]:
        wanted = normalize_target_name(target_name)
        exact = {normalize_target_name(key): key for key in self.modality_priors}
        if wanted in exact:
            key = exact[wanted]
            return key, self.modality_priors[key]
        candidates = [
            key
            for key, normalized in exact.items()
            if wanted and (wanted in normalized or normalized in wanted)
        ]
        if len(candidates) == 1:
            return candidates[0], self.modality_priors[candidates[0]]
        return None

    @staticmethod
    def _feature_logscore(
        features: Sequence[float], params: PriorParams
    ) -> Tuple[float, List[float]]:
        logscore = 0.0
        clipped: List[float] = []
        for value, (alpha, beta_value) in zip(features, params):
            x = float(np.clip(value, 1e-6, 1.0 - 1e-6))
            clipped.append(x)
            logscore += float(beta.logpdf(x, float(alpha), float(beta_value)))
        return logscore, clipped

    @staticmethod
    def _threshold_logscore(
        log_scores: Sequence[float], sigma: float
    ) -> Optional[float]:
        if not log_scores:
            return None
        values = np.asarray(log_scores, dtype=np.float64)
        if not np.all(np.isfinite(values)):
            raise ComponentError("All component scores must be finite")
        shift = float(np.max(values))
        scaled_scores = np.exp(values - shift)
        margin = float(np.mean(scaled_scores) - sigma * np.std(scaled_scores))
        if margin <= 0:
            return None
        return shift + float(np.log(margin))

    def refine(
        self,
        labels: np.ndarray,
        *,
        image: np.ndarray,
        label_targets: Mapping[LabelId, Any],
        probabilities: Optional[Mapping[LabelId, np.ndarray]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        labels = np.asarray(labels).astype(np.int64, copy=False)
        if labels.ndim not in (2, 3):
            raise ComponentError("labels must be 2D or 3D")
        rgb = _normalize_image(image)
        if rgb.shape[: labels.ndim] != labels.shape:
            raise ComponentError(
                f"label/image shape mismatch: labels {labels.shape}, image {rgb.shape}"
            )
        if probabilities is None:
            probabilities = {}

        structure = _component_structure(labels.ndim)
        candidates: List[Dict[str, Any]] = []
        for label_id, target_name in sorted(label_targets.items()):
            class_mask = labels == int(label_id)
            if not np.any(class_mask):
                continue
            resolved = self.resolve_prior(target_name)
            prob = probabilities.get(int(label_id))
            if prob is None:
                prob_array = None
            else:
                prob_array = np.asarray(prob, dtype=float)
                if prob_array.shape != labels.shape:
                    raise ComponentError(
                        f"probability map for label {label_id} has shape "
                        f"{prob_array.shape}, expected {labels.shape}"
                    )
                if not np.all(np.isfinite(prob_array)) or np.any(
                    (prob_array < 0.0) | (prob_array > 1.0)
                ):
                    raise ComponentError(
                        f"probability map for label {label_id} must be finite "
                        "and within [0, 1]"
                    )
            if resolved is not None and prob_array is None:
                raise ComponentError(
                    f"label {label_id} ({target_name}) requires a probability "
                    "map for component scoring"
                )

            connected, component_count = ndimage.label(class_mask, structure=structure)
            for component in range(1, component_count + 1):
                component_mask = connected == component
                size = int(np.count_nonzero(component_mask))
                if size < self.min_voxels:
                    continue
                probability = (
                    float(np.mean(prob_array[component_mask]))
                    if prob_array is not None
                    else 1.0
                )
                intensities = rgb[component_mask].reshape(-1, rgb.shape[-1]).mean(axis=0)
                features = [probability, float(intensities[0]), float(intensities[1]), float(intensities[2])]
                item = {
                    "label_id": int(label_id),
                    "target": str(target_name),
                    "component": component,
                    "size": size,
                    "features": features,
                    "log_score": None,
                    "prior_target": resolved[0] if resolved else None,
                    "keep": True,
                }
                if resolved is not None:
                    item["log_score"], item["clipped_features"] = self._feature_logscore(
                        features, resolved[1]
                    )
                candidates.append(item)

        scored = [item for item in candidates if item.get("log_score") is not None]
        threshold = self._threshold_logscore(
            [float(item["log_score"]) for item in scored],
            self.threshold_sigma,
        )
        if threshold is not None:
            for item in scored:
                if float(item["log_score"]) < threshold:
                    item["keep"] = False

        refined = labels.copy()
        removed = 0
        for item in candidates:
            if not item["keep"]:
                # Re-identify the original connected component by the source
                # label array, so filtering one class does not shift another.
                component_mask = (
                    ndimage.label(labels == item["label_id"], structure=structure)[0]
                    == item["component"]
                )
                refined[component_mask] = 0
                removed += 1

        return refined, {
            "modality": self.modality,
            "threshold_log_score": threshold,
            "threshold_scope": "all_scored_components",
            "threshold_sigma": self.threshold_sigma,
            "component_count": len(candidates),
            "scored_component_count": len(scored),
            "removed_components": removed,
            "components": candidates,
        }

    # === CINE EXTENSION ===
    def associate(self, frames, spacing, dt) -> np.ndarray:
        """Find the highest-scoring closed track with a second-order motion cost."""
        count = len(frames)
        width = max(map(len, frames))
        centers = np.zeros((count, width, 2))
        sizes = np.zeros((count, width, 2))
        score = np.full((count, width), -np.inf)
        priors = (self.resolve_prior("left ventricle"), self.resolve_prior("myocardium"))
        peaks = [
            sum(beta.logpdf((a - 1) / (a + b - 2), a, b) for a, b in params)
            for _, params in priors
        ]
        for t, pairs in enumerate(frames):
            for j, (cavity, wall) in enumerate(pairs):
                centers[t, j] = cavity["center"]
                sizes[t, j] = np.log([cavity["size"], wall["size"]])
                # Temper the tails so a single unusual phase cannot decide the cycle.
                loss = np.maximum(0, np.subtract(
                    peaks, [cavity["log_score"], wall["log_score"]]))
                offset = np.linalg.norm(np.subtract(cavity["center"], wall["center"]))
                score[t, j] = (
                    -np.dot([9., 8.], np.log1p(loss / [9., 8.]))
                    - 2.0 * np.log1p((offset / 5.)**2)
                    - 0.20 * (not cavity["keep"]) - 0.12 * (not wall["keep"])
                )

        velocity = centers[:, None, :, :] - np.roll(centers, 1, axis=0)[:, :, None, :]
        size_change = sizes[:, None, :, :] - np.roll(sizes, 1, axis=0)[:, :, None, :]
        # Adjacent phases span the same fraction of the heartbeat within a cine.
        speed = np.linalg.norm(velocity, axis=-1)
        speed_cost = 0.06 * speed**2 + 0.36 * np.maximum(speed - 3.5, 0.)**2
        speed_cost += np.sum(size_change**2 * [3.0, 1.1], axis=-1)
        acceleration = velocity[:, None] - np.roll(velocity, 1, axis=0)[:, :, :, None]
        change = np.linalg.norm(acceleration, axis=-1)
        acceleration_cost = 0.14 * change**2 + 0.24 * np.maximum(change - 3.5, 0.)**2

        best_score = -np.inf
        best_path = np.empty(count, dtype=np.intp)
        for first in range(len(frames[0])):
            for second in range(len(frames[1])):
                value = np.full((width, width), -np.inf)
                value[first, second] = score[0, first] + score[1, second]
                value[first, second] -= speed_cost[1, first, second]
                previous = []
                for t in range(2, count):
                    transition = value[:, :, None] - acceleration_cost[t]
                    previous.append(transition.argmax(axis=0))
                    value = transition.max(axis=0) + score[t] - speed_cost[t]
                # Restore the transition and both acceleration costs at the seam.
                closed = (value - speed_cost[0, :, first][None, :]
                          - acceleration_cost[0, :, :, first]
                          - acceleration_cost[1, :, first, second][None, :])
                final_pair = np.unravel_index(closed.argmax(), closed.shape)
                if closed[final_pair] > best_score:
                    best_score = closed[final_pair]
                    best_path[-2:] = final_pair
                    for t in range(count - 1, 1, -1):
                        best_path[t - 2] = previous[t - 2][best_path[t - 1], best_path[t]]
        return best_path

    def delineate(self, image, labels, confidence, centers, spacing, dt):
        # Remove calibrated slice interference, fit each periodic cine and
        # suppress the high spatial frequency across the three planes.
        t=len(self.depth)
        stack=image.reshape(3,t,*image.shape[1:])
        clean=np.einsum('tij,jthw->ithw',np.linalg.inv(self.mixing),stack)
        clean=np.clip(clean,0,255)
        fit=np.stack([self._single(im,labels[q],confidence[q],centers[q],spacing,dt)
                      for im,q in zip(clean,[slice(k*t,(k+1)*t) for k in range(3)])])
        # Preserve first-harmonic translations and static taper. Pool the
        # bending residual more heavily in low-contrast sectors.
        a=np.arange(72)*np.pi/36
        uv=np.stack([np.sin(a),np.cos(a)],1)
        bend=fit[1]-.5*(fit[0]+fit[2])
        origin=((bend.mean(1)@uv)@uv.T/36)[:,None]
        dc=(bend-origin).mean((0,2),keepdims=True)
        noise=bend-origin-dc
        def signal(s):
            r=fit[s]
            def sample(radius):
                pts=centers[s*t:(s+1)*t,:,None]+uv.T*radius[:,None]
                return np.stack([ndimage.map_coordinates(im,p,order=1) for im,p in zip(clean[s],pts)])
            wall=sample(r.mean(1))
            contrast=np.stack([sample(r[:,0]-4)-wall,sample(r[:,1]+4)-wall],1)
            return np.clip(ndimage.gaussian_filter(contrast,(.8,0,2),mode='wrap')/60,.1,1.)
        uncertainty=np.stack([1/signal(s)**2 for s in range(3)])
        coeff=np.array([-.5,1.,-.5])[:,None,None,None]
        den=(coeff**2*uncertainty).sum(0)
        fit-=.83*coeff*uncertainty*noise/den
        return _balance(fit.reshape(-1,2,72),self.depth)

    def _single(self, image, labels, confidence, centers, spacing, dt) -> np.ndarray:
        """Fit and regularize the two signed image transitions around the LV."""
        row, col = centers.T
        _, height, width = image.shape
        cap = np.minimum.reduce([row, col, height - 1 - row, width - 1 - col,
                                 np.full_like(row, 33.)])
        seed, grid, evidence = _cine_polar_observations(
            image, labels, confidence, centers, cap)
        radii = _cine_find_edges(seed, grid, evidence, cap)
        radii = _cine_fit_edges(image, centers, radii, cap)
        return _cine_geometry(radii, cap)


def _cine_geometry(radii, cap):
    limit = cap[:, None]
    # Use a small margin for the inclusive geometry checks after subtraction.
    gap = np.minimum(1.50000001, limit - 3.)
    inner = np.clip(radii[:, 0], 3., limit - gap)
    outer = np.clip(radii[:, 1], inner + gap, limit)
    result = np.stack((inner, outer), axis=1)
    steep = np.any(np.abs(result - np.roll(result, 1, axis=-1)) > 4., axis=(1, 2))
    if np.any(steep):
        # The upper and lower Lipschitz envelopes preserve the wall gap because
        # each envelope is monotone and commutes with adding a constant.
        surface = result[steep]
        low, high = surface.copy(), surface.copy()
        for step in range(1, 9):
            delta = step * 3.99999999
            for shift in (-step, step):
                neighbor = np.roll(surface, shift, axis=-1)
                low = np.minimum(low, neighbor + delta)
                high = np.maximum(high, neighbor - delta)
        result[steep] = .5 * (low + high)
    return result


def _cine_polar_observations(image, labels, confidence, centers, cap):
    angles = np.arange(72) * (2. * np.pi / 72)
    grid = np.arange(0., 36.01, .25)
    directions = np.array([np.sin(angles), np.cos(angles)])
    coordinates = centers.T[:, :, None, None] + directions[:, None, :, None] * grid
    seed = np.empty((len(image), 2, 72))
    profiles = np.empty((len(image), 72, len(grid)), dtype=np.float32)
    probability = np.empty((len(image), 2, 72, len(grid)), dtype=np.float32)
    structure = _component_structure(2)
    for t, (frame, lab, conf) in enumerate(zip(image, labels, confidence)):
        coord = coordinates[:, t]
        masks = []
        for k in (1, 2):
            ids, n = ndimage.label(lab == k, structure)
            centroids = ndimage.center_of_mass(lab == k, ids, np.arange(1, n + 1))
            index = np.argmin(np.sum((np.asarray(centroids) - centers[t])**2, axis=1))
            masks.append(ids == index + 1)
        cavity = ndimage.binary_fill_holes(masks[0], structure)
        envelope = ndimage.binary_fill_holes(cavity | masks[1], structure)
        for k, mask in enumerate((cavity, envelope)):
            membership = ndimage.map_coordinates(mask.astype(np.float32), coord, order=1)
            inside = membership >= .5
            hit = np.where(inside, np.arange(len(grid)), 0).max(axis=-1)
            following = np.minimum(hit + 1, len(grid) - 1)
            ray = np.arange(72)
            fraction = (membership[ray, hit] - .5) / np.maximum(
                membership[ray, hit] - membership[ray, following], 1.e-6)
            boundary = grid[hit] + .25 * np.clip(fraction, 0., 1.)
            area_radius = np.sqrt(np.count_nonzero(mask) / np.pi)
            boundary = np.where(hit > 0, boundary, area_radius)
            seed[t, k] = ndimage.gaussian_filter1d(boundary, 1.25, mode="wrap")
        profiles[t] = ndimage.map_coordinates(frame, coord, order=1, output=np.float32)
        probability[t, 0] = ndimage.map_coordinates(conf[0], coord, order=1)
        union = conf[0] + conf[1] - conf[0] * conf[1]
        probability[t, 1] = ndimage.map_coordinates(union, coord, order=1)

    gradient = ndimage.gaussian_filter1d(profiles, 2.4, order=1, axis=-1) * 4.
    gradient = ndimage.gaussian_filter1d(gradient, .75, axis=-2, mode="wrap")
    evidence = np.arcsinh(gradient[:, None] * np.array([-1., 1.])[None, :, None, None] / 5.)
    prob_gradient = ndimage.gaussian_filter1d(probability, 4., order=1, axis=-1)
    evidence += .14 * np.tanh(-16. * prob_gradient)
    return _cine_geometry(seed, cap), grid, evidence


def _cine_penalty(count, angular_cutoff, time_cutoff, origin_motion=True):
    angular = np.arange(37) / angular_cutoff
    temporal = np.abs(np.fft.fftfreq(count) * count)[:, None] / time_cutoff
    penalty = angular**6 + temporal**6 + 2. * angular**4 * temporal**4
    if origin_motion:
        # Motion of the observed centroid chiefly changes the first harmonic.
        penalty[:, 1] = angular[1]**6 + .035 * temporal[:, 0]**6
    return penalty[:, None, :]


def _cine_smooth(force, weight, penalty, start, thickness, cross=0.):
    """Solve a weighted periodic least-squares problem by preconditioned CG."""
    from scipy import fft

    def spectral(values, common, differential):
        # The two spectral modes are the mean radius and the wall thickness.
        transform = fft.rfft2(values, axes=(0, 2))
        transform = (.5 * (common + differential) * transform
                     + .5 * (common - differential) * transform[:, ::-1])
        return fft.irfft2(transform, s=(values.shape[0], 72), axes=(0, 2))

    mean_weight = max(.12, float(weight.mean()))
    inverse = 1. / (mean_weight + penalty)
    inverse_thickness = 1. / (mean_weight + thickness)

    def data(values):
        return weight * values + cross * values[:, ::-1]

    def apply(values):
        return data(values) + spectral(values, penalty, thickness)

    solution = start.copy()
    residual = force - apply(solution)
    direction = spectral(residual, inverse, inverse_thickness)
    product = np.sum(residual * direction)
    for _ in range(19):
        if product < 1.e-10:
            break
        applied = apply(direction)
        step = product / np.sum(direction * applied)
        solution += step * direction
        residual -= step * applied
        transformed = spectral(residual, inverse, inverse_thickness)
        new_product = np.sum(residual * transformed)
        direction = transformed + (new_product / product) * direction
        product = new_product
    return solution


def _cine_find_edges(seed, grid, evidence, cap):
    count = len(seed)
    penalty = _cine_penalty(count, 7.0, max(2.85, .24 * count))
    thickness = _cine_penalty(count, 6.3, max(2.6, .22 * count), origin_motion=False)
    broad_shape = _cine_penalty(count, 4.9, max(2.45, .22 * count))
    broad_thickness = _cine_penalty(count, 4.5, max(2.25, .20 * count), origin_motion=False)
    radii = seed.copy()
    indices = np.arange(len(grid))
    separation = int(np.ceil(1.5 / (grid[1] - grid[0])))
    allowed = (grid >= 3.) & (grid <= cap[:, None, None, None])
    distance = grid - seed[..., None]
    coarse_cost = .066 * distance**2 / (1. + np.abs(distance) / 5.)
    coarse_cost += .095 * np.maximum(np.abs(distance) - 5.25, 0.)**2
    typical_wall = np.quantile(seed[:, 1] - seed[:, 0], .64)
    preferred_span = int(np.ceil((typical_wall + 1.5) / (grid[1] - grid[0])))
    wider_span = preferred_span + 9
    for iteration, rigidity in enumerate((.0, .09, .16, .24, .36, .43)):
        score = evidence - coarse_cost - rigidity * (grid - radii[..., None])**2
        score = np.where(allowed, score, -np.inf)
        inner_score = score[:, 0]
        # Compare pairs over successively wider wall bands. Strong image
        # evidence can outweigh the preference for a typical wall thickness.
        joint = []
        for span, cost in ((preferred_span, 0.), (wider_span, .55), (len(grid), 1.28)):
            window = span - separation + 1
            pooled = ndimage.maximum_filter1d(inner_score, window, axis=-1,
                                              origin=(window - 1) // 2,
                                              mode="constant", cval=-np.inf)
            joint.append(score[:, 1, :, separation:] + pooled[..., :-separation] - cost)
        joint = np.stack(joint, axis=-2)
        pair = joint.reshape(*joint.shape[:2], -1).argmax(axis=-1)
        band, outer_index = divmod(pair, joint.shape[-1])
        outer = outer_index + separation
        max_span = np.asarray([preferred_span, wider_span, len(grid)])[band]
        gap = outer[..., None] - indices
        inner = np.where((gap >= separation) & (gap <= max_span[..., None]),
                         inner_score, -np.inf).argmax(axis=-1)
        selected = np.stack((inner, outer), axis=1)
        observed = grid[selected]
        contrast = np.take_along_axis(evidence, selected[..., None], axis=-1)[..., 0]
        reference = np.quantile(contrast, .8, axis=(0, 2))[None, :, None]
        weight = np.clip((contrast - np.maximum(.53, .39 * reference)) / 1.28, 0., 1.)**2
        # Reduce the influence of competing edges that disagree with the
        # contour supported by the rest of the cycle.
        if rigidity > 0.:
            weight /= 1. + ((observed - radii) / 2.3)**4
        anchor = .014
        force = weight * observed + anchor * seed
        if iteration < 2:
            radii = _cine_smooth(force, weight + anchor, broad_shape, radii, broad_thickness)
        else:
            radii = _cine_smooth(force, weight + anchor, penalty, radii, thickness)
        radii = _cine_geometry(radii, cap)
    return radii


def _cine_fit_edges(image, centers, initial, cap):
    """Fit blurred intensity steps to the actual pixel centers."""
    from scipy.special import ndtr

    count = len(image)
    ray_count = initial.shape[-1]
    samples = []
    for t, (frame, (row, col)) in enumerate(zip(image, centers)):
        extent = initial[t, 1].max() + 7.
        top, bottom = max(0, int(row - extent)), min(frame.shape[0], int(row + extent) + 2)
        left, right = max(0, int(col - extent)), min(frame.shape[1], int(col + extent) + 2)
        dy, dx = np.ogrid[top:bottom, left:right]
        distance = np.hypot(dy - row, dx - col)
        angle = np.mod(np.arctan2(dy - row, dx - col) * (ray_count / (2. * np.pi)), ray_count)
        lower = angle.astype(np.intp) % ray_count
        frac = angle - np.floor(angle)
        upper = (lower + 1) % ray_count
        inside = initial[t, 0, lower] * (1. - frac) + initial[t, 0, upper] * frac
        outside = initial[t, 1, lower] * (1. - frac) + initial[t, 1, upper] * frac
        use = (distance >= inside - 7.) & (distance <= outside + 7.)
        samples.append((distance[use], frac[use], t * ray_count + lower[use],
                        t * ray_count + upper[use], frame[top:bottom, left:right][use],
                        (.5 * (inside + outside))[use]))
    distance, fraction, lower, upper, signal, midpoint = map(np.concatenate, zip(*samples))
    nearest = np.where(fraction < .5, lower, upper)
    offset = (distance - midpoint) * .25
    ones = np.ones_like(distance)

    def interpolate(field):
        values = field.reshape(-1, *field.shape[2:])
        mix = fraction if field.ndim == 2 else fraction[:, None]
        return values[lower] * (1. - mix) + values[upper] * mix

    def pool(values):
        angular = np.bincount(nearest, values, minlength=count * ray_count)
        return ndimage.gaussian_filter1d(angular.reshape(count, ray_count), 1.15, mode="wrap")

    base_penalty = _cine_penalty(count, 9.5, max(2.75, .24 * count))
    thickness_penalty = _cine_penalty(count, 8.75, max(2.65, .23 * count), origin_motion=False)
    radii = initial.copy()
    width = np.array([.95, .95])
    coefficients = None
    for iteration in range(12):
        smooth_radii = radii.transpose(0, 2, 1)
        slope = (np.roll(smooth_radii, -1, axis=1) - np.roll(smooth_radii, 1, axis=1))
        normal = 1. / np.sqrt(1. + (slope * (ray_count / (4. * np.pi)) / smooth_radii)**2)
        deviation = distance[:, None] - interpolate(smooth_radii)
        normal = interpolate(normal)
        scaled = deviation * normal / width
        bell = np.exp(-.5 * scaled**2) * (1. / np.sqrt(2. * np.pi))
        # The local intensity model has a baseline, a slope, and two steps.
        basis = [ones, offset, ndtr(-scaled[:, 0]), ndtr(scaled[:, 1])]
        # Fit the local plateaus as well as the transitions. Exclude distant
        # structures and taper the influence of pixels away from either edge.
        near = np.min(np.abs(deviation) * normal, axis=1)
        weight = np.exp(-.5 * (near / 3.0)**4)
        if coefficients is None:
            order = 4
            residual = signal.astype(float)
        else:
            local = interpolate(coefficients)
            expected = sum(b * local[:, k] for k, b in enumerate(basis))
            residual = signal - expected
            typical = 1.5 + pool(weight * np.abs(residual)) / np.maximum(pool(weight), 1.)
            threshold = np.clip(interpolate(typical) * 1.8, 4., 18.)
            weight *= np.minimum(1., threshold / np.maximum(np.abs(residual), .01))
            gradient = bell * local[:, 2:4] * normal / width
            gradient[:, 1] *= -1.
            basis.extend([gradient[:, 0], gradient[:, 1]])
            order = 6
            # Estimate blur widths jointly across the cine in the early iterations.
            if 1 < iteration < 8:
                basis.extend([gradient[:, 0] * deviation[:, 0] / width[0],
                              gradient[:, 1] * deviation[:, 1] / width[1]])
                order = 8

        system = np.empty((count, ray_count, order, order))
        rhs = np.empty((count, ray_count, order))
        for j, feature in enumerate(basis):
            weighted = weight * feature
            rhs[..., j] = pool(weighted * residual)
            for k in range(j + 1):
                system[..., j, k] = system[..., k, j] = pool(weighted * basis[k])
        diagonal = np.arange(order)
        system[..., diagonal, diagonal] += np.array(
            [.001, .60, .055, .055, 14., 14., 8., 8.])[:order]
        if coefficients is None:
            coefficients = np.linalg.solve(system, rhs[..., None])[..., 0]
            coefficients[..., 2:4] = np.clip(coefficients[..., 2:4], 0., 210.)
            continue

        # Eliminate the local intensity parameters before regularizing the radii.
        rhs[..., 1] -= .22 * coefficients[..., 1]
        nuisance = system[..., :4, :4]
        coupling = system[..., :4, 4:]
        profile = np.linalg.solve(nuisance, np.concatenate((rhs[..., :4, None], coupling), axis=-1))
        reduced = system[..., 4:, 4:] - coupling.swapaxes(-1, -2) @ profile[..., 1:]
        force = rhs[..., 4:] - (coupling.swapaxes(-1, -2) @ profile[..., :1])[..., 0]
        radial = reduced[..., :2, :2]
        if order == 8:
            width_coupling = reduced[..., :2, 2:]
            projected = np.linalg.solve(radial, np.concatenate(
                (force[..., :2, None], width_coupling), axis=-1))
            width_system = reduced[..., 2:, 2:] - width_coupling.swapaxes(-1, -2) @ projected[..., 1:]
            width_force = force[..., 2:] - (width_coupling.swapaxes(-1, -2) @ projected[..., :1])[..., 0]
            change = np.linalg.solve(width_system.sum(axis=(0, 1)), width_force.sum(axis=(0, 1)))
            change = np.clip(width + np.clip(change, -.22, .22), .35, 2.2) - width
            width += change
            force = force[..., :2] - (width_coupling @ change)
        update = np.linalg.solve(radial, force[..., :2, None])[..., 0]
        update = np.clip(update, -1.25, 1.25)
        info = np.diagonal(radial, axis1=-2, axis2=-1) - 14.
        reliability = np.clip(info / (info + 160.), 0., 1.) / (1. + (typical[..., None] / 12.)**2)
        reliability *= np.clip(coefficients[..., 2:4] / 12., 0., 1.)
        support = reliability.transpose(0, 2, 1)
        observed = radii + update.transpose(0, 2, 1)
        correlation = radial[..., 0, 1] / np.sqrt(np.maximum(info[..., 0] * info[..., 1], 1.))
        cross = (np.clip(correlation, -.92, .92) * np.sqrt(support[:, 0] * support[:, 1]))[:, None]
        anchor = .008
        # Add a weak diagonal prior where the image provides little edge evidence.
        diagonal_weight = support + anchor
        force = support * observed + anchor * initial + cross * observed[:, ::-1]
        next_radii = _cine_smooth(force, diagonal_weight, base_penalty, radii,
                                  thickness_penalty, cross)
        next_radii = _cine_geometry(next_radii, cap)

        shift = (next_radii - radii).transpose(0, 2, 1)
        if order == 8:
            shift = np.concatenate((shift, np.broadcast_to(change, shift.shape)), axis=-1)
        coefficients += profile[..., 0] - (profile[..., 1:] @ shift[..., None])[..., 0]
        coefficients[..., 2:4] = np.clip(coefficients[..., 2:4], 0., 210.)
        radii = next_radii
    return radii


def _balance(x,depth):
    # Minimal first-order radial correction shared by both interfaces.
    a,b=x.reshape(3,-1,2,72).transpose(2,0,1,3)
    mass=(b*b-a*a).mean((0,2))*depth
    delta=(mass.mean()-mass)/(2*depth*(a+b).mean((0,2)))
    a-=delta[None,:,None]
    b+=delta[None,:,None]
    return x
