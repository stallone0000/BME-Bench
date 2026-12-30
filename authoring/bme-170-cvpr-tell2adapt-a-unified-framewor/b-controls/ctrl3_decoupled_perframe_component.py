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
        # Decoupled per-frame argmax(log_score): ignores cyclic continuity & mimic flips
        out = np.zeros(len(frames), dtype=np.int64)
        for t, row in enumerate(frames):
            out[t] = int(np.argmax([p[0]["log_score"] + p[1]["log_score"] for p in row]))
        return out

    def delineate(self, image, labels, confidence, centers, spacing, dt):
        # Decoupled naive label-contour extraction: ignores image physics & temporal coupling
        T, H, W = image.shape
        theta = np.linspace(0.0, 2.0 * np.pi, 72, endpoint=False)
        cos_t, sin_t = np.cos(theta), np.sin(theta)
        r_grid = np.linspace(0.0, 34.0, 137)
        out = np.zeros((T, 2, 72), dtype=np.float64)
        for t in range(T):
            cy, cx = float(centers[t, 0]), float(centers[t, 1])
            ys = np.clip(cy + np.outer(sin_t, r_grid), 0, H - 1)
            xs = np.clip(cx + np.outer(cos_t, r_grid), 0, W - 1)
            lv_s = ndimage.map_coordinates((labels[t] == 1).astype(np.float64), [ys, xs], order=1, mode="nearest")
            w_s = ndimage.map_coordinates((labels[t] == 2).astype(np.float64), [ys, xs], order=1, mode="nearest")
            bmin = min(cy, H - 1.0 - cy, cx, W - 1.0 - cx, 33.0)
            for j in range(72):
                ex = np.where(lv_s[j, 8:] < 0.5)[0]
                ri = float(r_grid[8 + ex[0]]) if ex.size else 11.0
                sw = int(np.searchsorted(r_grid, max(2.0, ri - 0.5)))
                wo = np.where(w_s[j, sw:sw + 24] >= 0.5)[0]
                if wo.size:
                    wf = sw + int(wo[0])
                    we = np.where(w_s[j, wf:] < 0.5)[0]
                    ro = float(r_grid[wf + we[0]]) if we.size else ri + 5.0
                else:
                    ro = ri + 5.0
                out[t, 0, j] = np.clip(ri, 3.0, max(3.0, bmin - 1.5))
                out[t, 1, j] = np.clip(ro, out[t, 0, j] + 1.5, bmin)
            out[t, 0] = ndimage.gaussian_filter1d(out[t, 0], sigma=1.2, mode="wrap")
            out[t, 1] = ndimage.gaussian_filter1d(out[t, 1], sigma=1.2, mode="wrap")
            out[t, 0] = np.clip(out[t, 0], 3.0, max(3.0, bmin - 1.5))
            out[t, 1] = np.clip(out[t, 1], out[t, 0] + 1.5, bmin)
        return out
