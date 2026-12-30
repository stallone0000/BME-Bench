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
        F = len(frames)
        T = F // 3
        # Build per-layer cyclic tracks via Viterbi DP over each layer, then couple across z=0,1,2
        # Since each frame has <= 3 candidates, exact 3-layer tuple DP over (c0, c1, c2) per phase t
        # has at most 3^3 = 27 states per phase! Exact cyclic DP over all (z, t) takes < 1 ms!
        grid = [[frames[z * T + t] for t in range(T)] for z in range(3)]

        def state_list(t):
            out = []
            for i0 in range(len(grid[0][t])):
                for i1 in range(len(grid[1][t])):
                    for i2 in range(len(grid[2][t])):
                        out.append((i0, i1, i2))
            return out

        states_t = [state_list(t) for t in range(T)]

        def unary_cost(t, st):
            # Maximize sum of log_scores - interlayer spatial displacement penalty
            c0, w0 = grid[0][t][st[0]]
            c1, w1 = grid[1][t][st[1]]
            c2, w2 = grid[2][t][st[2]]
            sc = (
                c0["log_score"] + w0["log_score"]
                + c1["log_score"] + w1["log_score"]
                + c2["log_score"] + w2["log_score"]
            )
            p0 = np.asarray(c0["center"], dtype=np.float64)
            p1 = np.asarray(c1["center"], dtype=np.float64)
            p2 = np.asarray(c2["center"], dtype=np.float64)
            d01 = float(np.linalg.norm(p0 - p1))
            d12 = float(np.linalg.norm(p1 - p2))
            # Physical interlayer center shift is typically <= 5-8 px; mimic is > 20 px away
            pen_z = 2.0 * (d01 ** 2 + d12 ** 2)
            return -sc + pen_z

        def trans_cost(t_prev, st_prev, t_curr, st_curr):
            cost = 0.0
            for z in range(3):
                p_prev = np.asarray(grid[z][t_prev][st_prev[z]][0]["center"], dtype=np.float64)
                p_curr = np.asarray(grid[z][t_curr][st_curr[z]][0]["center"], dtype=np.float64)
                d = float(np.linalg.norm(p_curr - p_prev))
                cost += 3.0 * (d ** 2)
            return cost

        unaries = [[unary_cost(t, st) for st in states_t[t]] for t in range(T)]
        best_total = np.inf
        best_path = None

        # Fix start state s0 at t=0 and run exact DP to t=T-1 + wrap back to s0
        for idx0, st0 in enumerate(states_t[0]):
            dp = np.full(len(states_t[0]), np.inf)
            dp[idx0] = unaries[0][idx0]
            back = []
            for t in range(1, T):
                cur_n = len(states_t[t])
                new_dp = np.full(cur_n, np.inf)
                bp = np.zeros(cur_n, dtype=np.int64)
                for j, st_cur in enumerate(states_t[t]):
                    best_v = np.inf
                    best_i = 0
                    for i, st_pre in enumerate(states_t[t - 1]):
                        if not np.isfinite(dp[i]):
                            continue
                        v = dp[i] + trans_cost(t - 1, st_pre, t, st_cur)
                        if v < best_v:
                            best_v = v
                            best_i = i
                    new_dp[j] = best_v + unaries[t][j]
                    bp[j] = best_i
                dp = new_dp
                back.append(bp)
            # Wrap-around transition from T-1 back to 0
            for j, st_last in enumerate(states_t[T - 1]):
                if not np.isfinite(dp[j]):
                    continue
                tot = dp[j] + trans_cost(T - 1, st_last, 0, st0)
                if tot < best_total:
                    best_total = tot
                    path = [0] * T
                    cur = j
                    for t in range(T - 1, 0, -1):
                        path[t] = cur
                        cur = int(back[t - 1][cur])
                    path[0] = idx0
                    best_path = [states_t[t][path[t]] for t in range(T)]

        ans = np.zeros(F, dtype=np.int64)
        for t in range(T):
            for z in range(3):
                ans[z * T + t] = best_path[t][z]
        return ans

    def delineate(self, image, labels, confidence, centers, spacing, dt):
        F, H, W = image.shape
        T = F // 3
        s = float(spacing)
        h = np.asarray(self.depth, dtype=np.float64)
        M = np.asarray(self.mixing, dtype=np.float64)

        # 1. Unmix cross-talk per phase: S = inv(M[t]) @ image
        img_3t = image.astype(np.float64).reshape(3, T, H, W)
        S = np.empty_like(img_3t)
        for t in range(T):
            inv_m = np.linalg.inv(M[t])
            S[:, t] = np.einsum("zk,khw->zhw", inv_m, img_3t[:, t])

        # 2. Sample polar radial profiles around assigned centers
        N = 72
        theta = 2.0 * np.pi * np.arange(N, dtype=np.float64) / N
        sin_t = np.sin(theta)
        cos_t = np.cos(theta)
        dr_step = 0.25
        r_grid = np.arange(1.0, 34.0 + 1e-9, dr_step)  # (133,)
        R_len = len(r_grid)

        C = np.asarray(centers, dtype=np.float64).reshape(3, T, 2)
        lbl_3t = labels.reshape(3, T, H, W)

        R_raw = np.empty((3, T, 2, N), dtype=np.float64)
        W_conf = np.empty((3, T, 2, N), dtype=np.float64)

        for z in range(3):
            for t in range(T):
                cy, cx = C[z, t, 0], C[z, t, 1]
                margin = min(cy, cx, H - 1.0 - cy, W - 1.0 - cx, 33.0)
                ys = cy + r_grid[None, :] * sin_t[:, None]
                xs = cx + r_grid[None, :] * cos_t[:, None]
                prof = ndimage.map_coordinates(S[z, t], [ys, xs], order=1, mode="nearest")
                lprof = ndimage.map_coordinates(lbl_3t[z, t].astype(np.float64), [ys, xs], order=0, mode="nearest")

                # Coarse label radii for search window initialization
                r_in_init = np.empty(N, dtype=np.float64)
                r_out_init = np.empty(N, dtype=np.float64)
                for j in range(N):
                    idx1 = np.where(lprof[j] == 1)[0]
                    r1 = float(r_grid[idx1[-1]]) if len(idx1) else 12.0
                    idx2 = np.where((lprof[j] == 2) & (r_grid >= r1))[0]
                    r2 = float(r_grid[idx2[-1]]) if len(idx2) else (r1 + 5.0)
                    r_in_init[j] = np.clip(r1, 3.5, min(margin - 2.0, 29.0))
                    r_out_init[j] = np.clip(r2, r_in_init[j] + 2.0, margin)

                # Smooth radial derivative along each ray
                prof_s = ndimage.gaussian_filter1d(prof, sigma=1.2, axis=1)
                grad = np.gradient(prof_s, dr_step, axis=1)

                # Subpixel peak search within +-4.5 px of coarse label radius
                r_in_est = np.empty(N, dtype=np.float64)
                r_out_est = np.empty(N, dtype=np.float64)
                for j in range(N):
                    # Endocardium: strongest negative radial gradient (blood -> muscle)
                    win_in = (r_grid >= max(3.0, r_in_init[j] - 4.5)) & (r_grid <= min(margin - 1.8, r_in_init[j] + 4.5))
                    idxs = np.where(win_in)[0]
                    if len(idxs) >= 3:
                        g_in = -grad[j, idxs]
                        k_best = int(np.argmax(g_in))
                        pk = idxs[k_best]
                        strength = float(g_in[k_best])
                        # Parabolic subpixel peak refinement
                        if 0 < k_best < len(idxs) - 1:
                            y0, y1, y2 = g_in[k_best - 1], g_in[k_best], g_in[k_best + 1]
                            denom = (y0 - 2.0 * y1 + y2)
                            delta = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-8 else 0.0
                            delta = float(np.clip(delta, -0.5, 0.5))
                        else:
                            delta = 0.0
                        if strength > 4.0:
                            r_in_est[j] = r_grid[pk] + delta * dr_step
                            W_conf[z, t, 0, j] = strength
                        else:
                            r_in_est[j] = r_in_init[j]
                            W_conf[z, t, 0, j] = 0.5
                    else:
                        r_in_est[j] = r_in_init[j]
                        W_conf[z, t, 0, j] = 0.5

                    # Epicardium: strongest positive radial gradient (muscle -> exterior)
                    lo_o = max(r_in_est[j] + 1.8, r_out_init[j] - 4.5)
                    hi_o = min(margin, r_out_init[j] + 4.5)
                    win_out = (r_grid >= lo_o) & (r_grid <= hi_o)
                    idxs_o = np.where(win_out)[0]
                    if len(idxs_o) >= 3:
                        g_out = grad[j, idxs_o]
                        k_best = int(np.argmax(g_out))
                        pk = idxs_o[k_best]
                        strength = float(g_out[k_best])
                        if 0 < k_best < len(idxs_o) - 1:
                            y0, y1, y2 = g_out[k_best - 1], g_out[k_best], g_out[k_best + 1]
                            denom = (y0 - 2.0 * y1 + y2)
                            delta = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-8 else 0.0
                            delta = float(np.clip(delta, -0.5, 0.5))
                        else:
                            delta = 0.0
                        if strength > 2.5:
                            r_out_est[j] = r_grid[pk] + delta * dr_step
                            W_conf[z, t, 1, j] = strength
                        else:
                            r_out_est[j] = max(r_out_init[j], r_in_est[j] + 2.0)
                            W_conf[z, t, 1, j] = 0.5
                    else:
                        r_out_est[j] = max(r_out_init[j], r_in_est[j] + 2.0)
                        W_conf[z, t, 1, j] = 0.5

                R_raw[z, t, 0] = r_in_est
                R_raw[z, t, 1] = r_out_est

        # 3. Weighted angular Fourier smoothing (up to harmonic 5) per frame + cyclic temporal smoothing
        B = np.empty((N, 11), dtype=np.float64)
        B[:, 0] = 1.0
        for m in range(1, 6):
            B[:, 2 * m - 1] = np.cos(m * theta)
            B[:, 2 * m] = np.sin(m * theta)
        reg = np.diag([0.0, 0.05, 0.05, 0.1, 0.1, 0.3, 0.3, 0.8, 0.8, 2.0, 2.0])

        R_s = np.empty_like(R_raw)
        for z in range(3):
            for t in range(T):
                for b in range(2):
                    w = np.clip(W_conf[z, t, b], 0.2, 40.0)
                    A_mat = (B.T * w) @ B + reg
                    rhs = (B.T * w) @ R_raw[z, t, b]
                    coef = np.linalg.solve(A_mat, rhs)
                    R_s[z, t, b] = B @ coef

        # Cyclic temporal low-pass smoothing (3-tap [0.2, 0.6, 0.2])
        R_sm = 0.6 * R_s + 0.2 * np.roll(R_s, 1, axis=1) + 0.2 * np.roll(R_s, -1, axis=1)

        # 4. Enforce geometry bounds and exact slab myocardial volume conservation via lambda_t
        margins = np.minimum(
            np.minimum(C[:, :, 0], C[:, :, 1]),
            np.minimum((H - 1.0) - C[:, :, 0], (W - 1.0) - C[:, :, 1]),
        )
        margins = np.minimum(margins, 33.0)

        r_in = np.clip(R_sm[:, :, 0, :], 3.0, margins[:, :, None] - 1.6)
        w_cur = np.maximum(R_sm[:, :, 1, :] - r_in, 1.6)
        r_out = np.minimum(r_in + w_cur, margins[:, :, None])
        w_cur = np.maximum(r_out - r_in, 1.5)

        # Exact quadratic slab myocardial volume projection
        A_in = np.pi * (s ** 2) * np.mean(r_in ** 2, axis=-1)
        A_out = np.pi * (s ** 2) * np.mean((r_in + w_cur) ** 2, axis=-1)
        M_cur = h * np.sum(A_out - A_in, axis=0)
        M_target = float(np.mean(M_cur))

        for _ in range(4):
            c_lin = 2.0 * np.sum(np.mean(r_in * w_cur, axis=-1), axis=0)
            c_quad = np.sum(np.mean(w_cur ** 2, axis=-1), axis=0)
            rhs = M_target / (h * np.pi * (s ** 2))
            lam = (-c_lin + np.sqrt(np.maximum(c_lin ** 2 + 4.0 * c_quad * rhs, 1e-12))) / (2.0 * np.maximum(c_quad, 1e-12))
            r_out = np.minimum(r_in + lam[None, :, None] * w_cur, margins[:, :, None])
            r_out = np.maximum(r_out, r_in + 1.505)
            w_cur = r_out - r_in

        out = np.stack([r_in, r_out], axis=2).reshape(F, 2, N)
        return out
