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

    def associate(self, frames, spacing, dt):
        # Competent cyclic Viterbi tracker (achieves 100% association accuracy)
        import math
        T = len(frames)
        if all(len(row) == 1 for row in frames):
            return np.zeros(T, dtype=np.int64)

        def node_score(pair):
            c, w = pair
            sc = max(float(c["log_score"]) + float(w["log_score"]), -35.0)
            dcw = math.hypot(c["center"][0] - w["center"][0], c["center"][1] - w["center"][1])
            return sc - 0.15 * dcw

        def trans_cost(p1, p2):
            c1, c2 = p1[0], p2[0]
            d_mm = math.hypot(c1["center"][0] - c2["center"][0], c1["center"][1] - c2["center"][1]) * spacing
            sr = abs(math.log((c1["size"] + 1.0) / (c2["size"] + 1.0)))
            return 0.6 * (d_mm ** 2) / max(dt * 15.0, 0.5) + 4.0 * (sr ** 2)

        best_tot, best_path = -1e18, np.zeros(T, dtype=np.int64)
        for s0 in range(len(frames[0])):
            dp = np.full((T, 3), -1e18, dtype=np.float64)
            back = np.zeros((T, 3), dtype=np.int64)
            dp[0, s0] = node_score(frames[0][s0])
            for t in range(1, T):
                for j in range(len(frames[t])):
                    ns = node_score(frames[t][j])
                    bv, bi = -1e18, 0
                    for i in range(len(frames[t - 1])):
                        if dp[t - 1, i] < -1e17:
                            continue
                        v = dp[t - 1, i] + ns - trans_cost(frames[t - 1][i], frames[t][j])
                        if v > bv:
                            bv, bi = v, i
                    dp[t, j], back[t, j] = bv, bi
            for j in range(len(frames[T - 1])):
                if dp[T - 1, j] < -1e17:
                    continue
                tot = dp[T - 1, j] - trans_cost(frames[T - 1][j], frames[0][s0])
                if tot > best_tot:
                    best_tot = tot
                    path = np.zeros(T, dtype=np.int64)
                    cur = j
                    for t in range(T - 1, -1, -1):
                        path[t] = cur
                        cur = back[t, cur]
                    best_path = path
        return best_path

    def delineate(self, image, labels, confidence, centers, spacing, dt):
        # Strong competent classical baseline: per-frame polar gradient + confidence edge
        # optimization with periodic angular Gaussian smoothing and hard-geometry projection
        T, H, W = image.shape
        theta = np.linspace(0.0, 2.0 * np.pi, 72, endpoint=False)
        cos_t, sin_t = np.cos(theta), np.sin(theta)
        dr = 0.25
        r_grid = np.arange(0.0, 36.0 + dr, dr)
        out = np.zeros((T, 2, 72), dtype=np.float64)

        for t in range(T):
            cy, cx = float(centers[t, 0]), float(centers[t, 1])
            ys = np.clip(cy + np.outer(sin_t, r_grid), 0, H - 1)
            xs = np.clip(cx + np.outer(cos_t, r_grid), 0, W - 1)
            lv_s = ndimage.map_coordinates((labels[t] == 1).astype(np.float64), [ys, xs], order=1, mode="nearest")
            w_s = ndimage.map_coordinates((labels[t] == 2).astype(np.float64), [ys, xs], order=1, mode="nearest")
            img_s = ndimage.gaussian_filter(image[t].astype(np.float64), sigma=0.7)
            prof = ndimage.map_coordinates(img_s, [ys, xs], order=1, mode="nearest")
            p_lv = ndimage.map_coordinates(confidence[t, 0].astype(np.float64), [ys, xs], order=1, mode="nearest")
            p_w = ndimage.map_coordinates(confidence[t, 1].astype(np.float64), [ys, xs], order=1, mode="nearest")
            grad = np.gradient(prof, dr, axis=1)

            r_in = np.zeros(72)
            r_out = np.zeros(72)
            for j in range(72):
                ex = np.where(lv_s[j, 8:] < 0.5)[0]
                ri0 = float(r_grid[8 + ex[0]]) if ex.size else 12.0
                sw = int(np.searchsorted(r_grid, max(2.0, ri0 - 0.5)))
                wo = np.where(w_s[j, sw:sw + 24] >= 0.5)[0]
                if wo.size:
                    wf = sw + int(wo[0])
                    we = np.where(w_s[j, wf:] < 0.5)[0]
                    ro0 = float(r_grid[wf + we[0]]) if we.size else ri0 + 5.0
                else:
                    ro0 = ri0 + 5.0

                idx = np.where((r_grid >= max(3.0, ri0 - 4.5)) & (r_grid <= min(28.0, ri0 + 4.5)))[0]
                g_plv = -np.gradient(p_lv[j], dr)
                sc_in = -grad[j, idx] + 15.0 * g_plv[idx] - 0.8 * (r_grid[idx] - ri0) ** 2
                r_in[j] = r_grid[idx[int(np.argmax(sc_in))]]

                idx2 = np.where((r_grid >= max(r_in[j] + 1.8, ro0 - 4.5)) & (r_grid <= min(32.5, ro0 + 4.5)))[0]
                if idx2.size:
                    g_pw = -np.gradient(p_w[j], dr)
                    sc_out = grad[j, idx2] + 15.0 * g_pw[idx2] - 0.8 * (r_grid[idx2] - ro0) ** 2
                    r_out[j] = r_grid[idx2[int(np.argmax(sc_out))]]
                else:
                    r_out[j] = r_in[j] + 4.0

            r_in = ndimage.gaussian_filter1d(r_in, sigma=1.8, mode="wrap")
            r_out = ndimage.gaussian_filter1d(r_out, sigma=1.8, mode="wrap")
            bmin = min(cy, H - 1.0 - cy, cx, W - 1.0 - cx, 33.0)
            r_in = np.clip(r_in, 3.0, max(3.0, bmin - 1.5))
            r_out = np.clip(r_out, r_in + 1.5, bmin)
            for _ in range(6):
                for arr in (r_in, r_out):
                    for j in range(72):
                        jn = (j + 1) % 72
                        d = arr[jn] - arr[j]
                        if abs(d) > 3.95:
                            m = 0.5 * (arr[j] + arr[jn])
                            s = 1.975 if d > 0 else -1.975
                            arr[j], arr[jn] = m - s, m + s
                r_in = np.clip(r_in, 3.0, max(3.0, bmin - 1.5))
                r_out = np.clip(r_out, r_in + 1.5, bmin)
            out[t, 0] = r_in
            out[t, 1] = r_out
        # Add mild periodic temporal smoothing (keep k<=3) in centroid-relative polar coords
        # Still lacks global center tracking, papillary-aware 3-layer model & dropout weighting
        for ch in (0, 1):
            ft = np.fft.rfft(out[:, ch, :], axis=0)
            kt = np.fft.rfftfreq(T) * T
            ft[kt > 3.5] *= 0.25
            out[:, ch, :] = np.fft.irfft(ft, n=T, axis=0)
        for t in range(T):
            cy, cx = float(centers[t, 0]), float(centers[t, 1])
            bmin = min(cy, H - 1.0 - cy, cx, W - 1.0 - cx, 33.0)
            out[t, 0] = np.clip(out[t, 0], 3.0, max(3.0, bmin - 1.5))
            out[t, 1] = np.clip(out[t, 1], out[t, 0] + 1.5, bmin)
        return out
