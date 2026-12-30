"""Deterministic 3D physical deformable endoscopic surgical scene simulator.

Private benchmark suite generator (used in authoring evaluation and hidden
verifier tests; never shipped inside `/workspace/`).

Coordinate & Camera Conventions (exact match to CUDA Gaussian rasterizer):
- World coordinates (X, Y, Z) in millimeters (mm), right-handed (+X right, +Y down, +Z forward).
- World-to-camera transform: p_cam = R.T @ p_world + T  (so camera center C_w = -R @ T).
- Pixel coordinates u in [0, W-1], v in [0, H-1] with principal point
  cx = (W - 1) / 2.0, cy = (H - 1) / 2.0, matching ndc2Pix((v + 1)*S - 1) * 0.5.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch


@dataclass
class RegimeSpec:
    name: str
    family: str  # "hepatobiliary" or "renal"
    seed: int
    H: int = 120
    W: int = 160
    feature_dim: int = 512
    n_train: int = 16
    n_test: int = 6
    # Camera parallax / motion
    train_az_deg: float = 12.0
    train_el_deg: float = 7.0
    test_az_deg: float = 20.0
    test_el_deg: float = 12.0
    test_zoom_mm: float = 6.0
    # Temporal sampling
    temporal_gap: Optional[Tuple[float, float]] = None
    extrap_t: Optional[float] = None
    # Tissue deformation
    resp_amp_mm: Tuple[float, float, float] = (2.2, 1.8, 4.5)
    resp_freq: float = 1.5
    peristalsis_amp_mm: float = 1.5
    traction_amp_mm: float = 4.0
    # Tool kinematics
    n_tools: int = 2
    tool_speed: float = 1.0
    tool_entry_t: float = 0.0  # >0 means primary tool enters mid-sequence
    tool_close_pass: bool = False
    # Dynamic semantic transition (coagulation / bleeding zone evolving in time)
    dynamic_semantic_zone: bool = False
    # Intra-operative clinical artifacts (training frames ONLY!)
    smoke_frac: float = 0.0
    bleeding_burst_frac: float = 0.0
    specular_glare_strength: float = 0.15
    depth_noise_mm: float = 0.35
    depth_dropout_frac: float = 0.03
    depth_outlier_frac: float = 0.0
    depth_edge_flyers: bool = False
    vlm_region_corrupt_frac: float = 0.0
    vlm_embed_noise: float = 0.06
    vlm_boundary_leak: bool = False


class SurgicalEmbeddingSpace:
    """Deterministic hierarchical 512-D vision-language embedding space."""

    CANONICAL_PHRASES = ("object", "things", "stuff", "texture")

    FAMILIES = {
        "hepatobiliary": {
            "classes": [
                ("Abdominal Wall", "cavity", False),
                ("Liver", "parenchyma", False),
                ("Gallbladder", "biliary", False),
                ("Fat", "stroma", False),
                ("Cystic Duct", "biliary", True),
                ("Hepatic Vein", "parenchyma", True),
                ("Grasper", "tool", False),
                ("L-hook Electrocautery", "tool", True),
                ("Cauterized Tissue", "parenchyma", True),
            ],
            "safety_pairs": [
                ("L-hook Electrocautery", "Cystic Duct"),
                ("Grasper", "Hepatic Vein"),
            ],
        },
        "renal": {
            "classes": [
                ("Background Tissue", "cavity", False),
                ("Kidney Parenchyma", "parenchyma", False),
                ("Covered Kidney", "parenchyma", False),
                ("Small Intestine", "stroma", False),
                ("Renal Artery", "vascular", True),
                ("Ureter", "vascular", True),
                ("Instrument Clasper", "tool", False),
                ("Suction Instrument", "tool", True),
                ("Thermal Coagulation Zone", "parenchyma", True),
            ],
            "safety_pairs": [
                ("Instrument Clasper", "Renal Artery"),
                ("Suction Instrument", "Ureter"),
            ],
        },
    }

    def __init__(self, family: str, dim: int = 512, seed: int = 0) -> None:
        self.family = family
        self.dim = dim
        meta = self.FAMILIES[family]
        self.class_names = [c[0] for c in meta["classes"]]
        self.class_groups = [c[1] for c in meta["classes"]]
        self.critical_classes = {c[0] for c in meta["classes"] if c[2]}
        self.safety_pairs = list(meta["safety_pairs"])

        rng = np.random.default_rng(seed + 7919)
        unique_groups = sorted(set(self.class_groups))
        n_basis = 1 + len(unique_groups) + len(self.class_names) + len(self.CANONICAL_PHRASES)
        raw = rng.standard_normal((dim, n_basis)).astype(np.float64)
        q, _ = np.linalg.qr(raw)
        q = q.T

        idx = 0
        u_canon = q[idx]
        idx += 1
        u_group = {g: q[idx + i] for i, g in enumerate(unique_groups)}
        idx += len(unique_groups)
        u_class = {c: q[idx + i] for i, c in enumerate(self.class_names)}
        idx += len(self.class_names)
        u_neg = q[idx : idx + len(self.CANONICAL_PHRASES)]

        a_c = 0.55
        a_g = 0.28
        a_s = math.sqrt(max(1.0 - a_c * a_c - a_g * a_g, 1e-6))

        self.class_embeds: Dict[str, np.ndarray] = {}
        self.class_embeds_arr = np.zeros((len(self.class_names), dim), dtype=np.float32)
        for ci, (cname, grp, _) in enumerate(meta["classes"]):
            v = a_c * u_canon + a_g * u_group[grp] + a_s * u_class[cname]
            v = v / (np.linalg.norm(v) + 1e-12)
            self.class_embeds[cname] = v.astype(np.float32)
            self.class_embeds_arr[ci] = v.astype(np.float32)

        b0 = 0.86
        b1 = math.sqrt(1.0 - b0 * b0)
        self.canonical_embeds = np.zeros((len(self.CANONICAL_PHRASES), dim), dtype=np.float32)
        for mi in range(len(self.CANONICAL_PHRASES)):
            v = b0 * u_canon + b1 * u_neg[mi]
            v = v / (np.linalg.norm(v) + 1e-12)
            self.canonical_embeds[mi] = v.astype(np.float32)


def make_orbit_camera(
    look_at: np.ndarray,
    az_deg: float,
    el_deg: float,
    dist_mm: float,
    roll_deg: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (R, T) in upstream getWorld2View2 convention: p_cam = R.T @ p_world + T."""
    az = math.radians(az_deg)
    el = math.radians(el_deg)
    cam_pos = look_at + dist_mm * np.array(
        [-math.sin(az) * math.cos(el), math.sin(el), -math.cos(az) * math.cos(el)],
        dtype=np.float64,
    )
    fwd = look_at - cam_pos
    fwd = fwd / (np.linalg.norm(fwd) + 1e-12)
    down = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    right = np.cross(down, fwd)
    right = right / (np.linalg.norm(right) + 1e-12)
    true_down = np.cross(fwd, right)
    true_down = true_down / (np.linalg.norm(true_down) + 1e-12)

    if abs(roll_deg) > 1e-6:
        cr, sr = math.cos(math.radians(roll_deg)), math.sin(math.radians(roll_deg))
        r_new = cr * right + sr * true_down
        d_new = -sr * right + cr * true_down
        right, true_down = r_new, d_new

    R = np.stack([right, true_down, fwd], axis=1)
    T = -R.T @ cam_pos
    return R.astype(np.float32), T.astype(np.float32)


def _ray_capsules_batched_gpu(
    ro_single: torch.Tensor,  # [3]
    rd: torch.Tensor,  # [N, 3] (tau = Z_cam)
    pa: torch.Tensor,  # [S, 3]
    pb: torch.Tensor,  # [S, 3]
    radii: torch.Tensor,  # [S]
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Batched exact ray-capsule intersection for S capsules simultaneously on GPU.

    Returns:
        best_tau [N], best_normal [N, 3], best_seg_idx [N] (-1 if no hit)
    """
    N = rd.shape[0]
    S = pa.shape[0]
    rd_len = rd.norm(dim=-1, keepdim=True).clamp(min=1e-8)  # [N, 1]
    d = rd / rd_len  # [N, 3]

    ba = pb - pa  # [S, 3]
    oa = ro_single[None, :] - pa  # [S, 3]
    baba = (ba * ba).sum(dim=-1).clamp(min=1e-8)  # [S]
    baoa = (oa * ba).sum(dim=-1)  # [S]
    oaoa = (oa * oa).sum(dim=-1)  # [S]

    # [N, S]
    bard = d @ ba.T
    rdoa = d @ oa.T

    a = baba[None, :] - bard * bard
    b = baba[None, :] * rdoa - baoa[None, :] * bard
    c = baba[None, :] * oaoa[None, :] - (baoa * baoa)[None, :] - (radii * radii * baba)[None, :]
    h = b * b - a * c

    inf = 1e9
    t_hit = torch.full((N, S), inf, device=rd.device, dtype=rd.dtype)

    valid_cyl = (h >= 0.0) & (a > 1e-8)
    t_cyl = (-b - torch.sqrt(h.clamp(min=0.0))) / a.clamp(min=1e-8)
    y_cyl = baoa[None, :] + t_cyl * bard
    hit_body = valid_cyl & (y_cyl > 0.0) & (y_cyl < baba[None, :]) & (t_cyl > 1.0)
    t_hit = torch.where(hit_body, t_cyl, t_hit)

    # Spherical endcaps at pa and pb
    r2 = (radii * radii)[None, :]
    for cap_pt in (pa, pb):
        oc = ro_single[None, :] - cap_pt  # [S, 3]
        b_cap = d @ oc.T  # [N, S]
        c_cap = (oc * oc).sum(dim=-1)[None, :] - r2  # [1, S]
        h_cap = b_cap * b_cap - c_cap
        t_cap = -b_cap - torch.sqrt(h_cap.clamp(min=0.0))
        hit_cap = (h_cap >= 0.0) & (t_cap > 1.0) & (t_cap < t_hit)
        t_hit = torch.where(hit_cap, t_cap, t_hit)

    min_t, best_s = t_hit.min(dim=1)  # [N], [N]
    has_hit = min_t < 1e8

    # Compute normals only for winning capsule per ray
    pa_w = pa[best_s]
    ba_w = ba[best_s]
    baba_w = baba[best_s]
    hit_pt = ro_single[None, :] + d * min_t.unsqueeze(-1)
    h_proj = (((hit_pt - pa_w) * ba_w).sum(dim=-1) / baba_w).clamp(0.0, 1.0)
    closest = pa_w + h_proj.unsqueeze(-1) * ba_w
    normal = hit_pt - closest
    normal = normal / normal.norm(dim=-1, keepdim=True).clamp(min=1e-8)

    tau = torch.where(has_hit, min_t / rd_len.squeeze(-1), torch.full_like(min_t, inf))
    best_idx = torch.where(has_hit, best_s, torch.full_like(best_s, -1))
    return tau, normal, best_idx


class SurgicalScenePhantom:
    """Physically consistent 4D deformable surgical cavity phantom."""

    def __init__(self, spec: RegimeSpec, device: str = "cuda") -> None:
        self.spec = spec
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.rng = np.random.default_rng(spec.seed)
        self.embed_space = SurgicalEmbeddingSpace(spec.family, dim=spec.feature_dim, seed=spec.seed)
        self.H = spec.H
        self.W = spec.W
        self.fx = 152.0
        self.fy = 152.0
        self.cx = (self.W - 1) / 2.0
        self.cy = (self.H - 1) / 2.0
        self.K = np.array(
            [[self.fx, 0.0, self.cx], [0.0, self.fy, self.cy], [0.0, 0.0, 1.0]],
            dtype=np.float32,
        )
        self.FoVx = float(2.0 * math.atan(self.W / (2.0 * self.fx)))
        self.FoVy = float(2.0 * math.atan(self.H / (2.0 * self.fy)))
        self.znear = 5.0
        self.zfar = 300.0
        self.look_at = np.array([0.0, 0.0, 112.0], dtype=np.float64)

        yy, xx = np.meshgrid(np.arange(self.H, dtype=np.float32), np.arange(self.W, dtype=np.float32), indexing="ij")
        nx = (xx - self.cx) / (0.485 * self.W)
        ny = (yy - self.cy) / (0.485 * self.H)
        self.valid_mask = ((nx * nx + ny * ny) <= 1.04) & (np.abs(nx) <= 0.98) & (np.abs(ny) <= 0.98)
        self.valid_t = torch.from_numpy(self.valid_mask.reshape(-1)).to(self.device)

        self.phase_r = float(self.rng.uniform(0.0, 2.0 * math.pi))
        self.phase_p = float(self.rng.uniform(0.0, 2.0 * math.pi))
        self.organ_shift_x = float(self.rng.uniform(-2.8, 2.8))
        self.organ_shift_y = float(self.rng.uniform(-2.2, 2.2))
        self.vessel_bend = float(self.rng.uniform(-3.0, 3.0))
        self.tool_phase = float(self.rng.uniform(-0.25, 0.25))

        u = torch.arange(self.W, device=self.device, dtype=torch.float32)
        v = torch.arange(self.H, device=self.device, dtype=torch.float32)
        gv, gu = torch.meshgrid(v, u, indexing="ij")
        dx = (gu - self.cx) / self.fx
        dy = (gv - self.cy) / self.fy
        dz = torch.ones_like(dx)
        self.rays_cam = torch.stack([dx, dy, dz], dim=-1).reshape(-1, 3)

        if spec.family == "hepatobiliary":
            self.class_colors = torch.tensor(
                [
                    [0.54, 0.28, 0.26],  # 0 Abdominal Wall
                    [0.58, 0.19, 0.17],  # 1 Liver
                    [0.42, 0.44, 0.24],  # 2 Gallbladder
                    [0.78, 0.65, 0.34],  # 3 Fat
                    [0.78, 0.68, 0.46],  # 4 Cystic Duct (critical)
                    [0.46, 0.13, 0.26],  # 5 Hepatic Vein (critical)
                    [0.56, 0.59, 0.63],  # 6 Grasper
                    [0.74, 0.66, 0.40],  # 7 L-hook Electrocautery (critical)
                    [0.32, 0.22, 0.20],  # 8 Cauterized Tissue (dynamic critical)
                ],
                device=self.device,
                dtype=torch.float32,
            )
        else:
            self.class_colors = torch.tensor(
                [
                    [0.52, 0.29, 0.27],  # 0 Background Tissue
                    [0.60, 0.23, 0.22],  # 1 Kidney Parenchyma
                    [0.68, 0.46, 0.38],  # 2 Covered Kidney
                    [0.72, 0.52, 0.44],  # 3 Small Intestine
                    [0.76, 0.15, 0.19],  # 4 Renal Artery (critical)
                    [0.79, 0.70, 0.50],  # 5 Ureter (critical)
                    [0.58, 0.61, 0.66],  # 6 Instrument Clasper
                    [0.42, 0.58, 0.68],  # 7 Suction Instrument (critical)
                    [0.30, 0.22, 0.20],  # 8 Thermal Coagulation Zone (dynamic critical)
                ],
                device=self.device,
                dtype=torch.float32,
            )

    def _tool_kinematics(self, t: float) -> List[Dict[str, Any]]:
        """Compute exact 3D kinematics of surgical instruments at time t in [0, 1]."""
        sp = self.spec
        tools: List[Dict[str, Any]] = []
        primary_cls = 7 if sp.family == "hepatobiliary" else 6
        secondary_cls = 6 if sp.family == "hepatobiliary" else 7

        if sp.tool_entry_t > 0.0:
            s_entry = float(np.clip((t - sp.tool_entry_t) / 0.18, 0.0, 1.0))
            s_entry = s_entry * s_entry * (3.0 - 2.0 * s_entry)
        else:
            s_entry = 1.0

        spd = sp.tool_speed
        ang = 2.0 * math.pi * (0.60 * spd * t) + self.tool_phase

        # Primary tool: hovers smoothly 3.0-18 mm anterior to the organ/vessel bed (never penetrates!)
        if sp.tool_close_pass:
            tip_x = -6.0 + 21.0 * t + 3.0 * math.sin(ang)
            tip_y = -7.0 + 9.0 * math.sin(math.pi * t)
            tip_z = 88.5 + 6.0 * math.sin(math.pi * t)
        else:
            tip_x = -10.0 + 24.0 * t + 4.0 * math.sin(ang)
            tip_y = -11.0 + 12.0 * t + 3.0 * math.cos(ang)
            tip_z = 84.5 + 7.0 * math.sin(math.pi * t + 0.3)

        retract = np.array([72.0, -52.0, 52.0], dtype=np.float64)
        tip_p = s_entry * np.array([tip_x, tip_y, tip_z], dtype=np.float64) + (1.0 - s_entry) * retract
        port_p = np.array([58.0, -44.0, 48.0], dtype=np.float64)
        axis = tip_p - port_p
        axis = axis / (np.linalg.norm(axis) + 1e-12)
        wrist_p = tip_p - axis * 12.0
        side = np.cross(axis, np.array([0.0, 0.0, 1.0]))
        if np.linalg.norm(side) < 1e-4:
            side = np.array([1.0, 0.0, 0.0])
        side = side / (np.linalg.norm(side) + 1e-12)
        hook_end = tip_p + 4.8 * (0.45 * axis + 0.89 * side)

        tools.append(
            {
                "cls": primary_cls,
                "segments": [
                    (port_p, wrist_p, 2.8),
                    (wrist_p, tip_p, 2.2),
                    (tip_p, hook_end, 1.6),
                ],
                "tip": tip_p,
            }
        )

        if sp.n_tools >= 2:
            ang2 = 2.0 * math.pi * (0.50 * spd * t + 0.35)
            tip2_x = 12.0 - 22.0 * t + 3.5 * math.cos(ang2)
            tip2_y = 12.0 - 13.0 * t + 2.8 * math.sin(ang2)
            tip2_z = 82.0 + 7.5 * math.cos(math.pi * t)
            tip2_p = np.array([tip2_x, tip2_y, tip2_z], dtype=np.float64)
            port2_p = np.array([-56.0, 42.0, 46.0], dtype=np.float64)
            axis2 = tip2_p - port2_p
            axis2 = axis2 / (np.linalg.norm(axis2) + 1e-12)
            wrist2_p = tip2_p - axis2 * 11.0
            jaw_open = 0.25 + 0.18 * math.sin(2.0 * math.pi * t)
            side2 = np.cross(axis2, np.array([0.0, 0.0, 1.0]))
            side2 = side2 / (np.linalg.norm(side2) + 1e-12)
            jaw_a = tip2_p + 5.2 * (axis2 + jaw_open * side2)
            jaw_b = tip2_p + 5.2 * (axis2 - jaw_open * side2)
            tools.append(
                {
                    "cls": secondary_cls,
                    "segments": [
                        (port2_p, wrist2_p, 2.9),
                        (wrist2_p, tip2_p, 2.3),
                        (tip2_p, jaw_a, 1.45),
                        (tip2_p, jaw_b, 1.45),
                    ],
                    "tip": tip2_p,
                }
            )
        else:
            tip2_x = -18.0 + 6.0 * math.sin(math.pi * t + 0.4)
            tip2_y = 14.0 - 4.0 * math.cos(math.pi * t)
            tip2_z = 88.0 + 4.0 * math.sin(2.0 * math.pi * t)
            tip2_p = np.array([tip2_x, tip2_y, tip2_z], dtype=np.float64)
            port2_p = np.array([-58.0, 44.0, 48.0], dtype=np.float64)
            axis2 = tip2_p - port2_p
            axis2 = axis2 / (np.linalg.norm(axis2) + 1e-12)
            wrist2_p = tip2_p - axis2 * 10.0
            tools.append(
                {
                    "cls": secondary_cls,
                    "segments": [
                        (port2_p, wrist2_p, 2.7),
                        (wrist2_p, tip2_p, 2.1),
                    ],
                    "tip": tip2_p,
                }
            )
        return tools

    def _tissue_displacement(
        self, u: torch.Tensor, v: torch.Tensor, t: float, tract_xy: Tuple[float, float]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        sp = self.spec
        w = 2.0 * math.pi * sp.resp_freq * t + self.phase_r
        soft = torch.exp(-(u * u + v * v) * (1.0 / (2.0 * 34.0 * 34.0)))
        dx = sp.resp_amp_mm[0] * (math.sin(w) + 0.25 * math.sin(2.0 * w)) * soft
        dy = sp.resp_amp_mm[1] * (math.cos(w) - 0.2 * math.sin(2.0 * w)) * soft
        dz = sp.resp_amp_mm[2] * (math.sin(w) + 0.3 * math.cos(2.0 * w)) * soft

        if sp.peristalsis_amp_mm > 0.0:
            wave = torch.sin(0.11 * u + 0.07 * v - 2.0 * math.pi * 1.2 * t + self.phase_p)
            dz = dz + sp.peristalsis_amp_mm * wave * soft

        if sp.traction_amp_mm > 0.0:
            tx, ty = tract_xy
            dist2 = (u - tx) ** 2 + (v - ty) ** 2
            kern = torch.exp(-dist2 * (1.0 / (2.0 * 14.0 * 14.0)))
            pull = math.sin(math.pi * t)
            dz = dz - sp.traction_amp_mm * pull * kern
            dx = dx + 0.35 * sp.traction_amp_mm * pull * ((tx - u) * (1.0 / 14.0)) * kern
            dy = dy + 0.35 * sp.traction_amp_mm * pull * ((ty - v) * (1.0 / 14.0)) * kern

        return dx, dy, dz

    def _base_bed_z(self, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        sx, sy = self.organ_shift_x, self.organ_shift_y
        z = 124.0 - 0.0040 * (u * u + v * v)
        z = z - 11.5 * torch.exp(-((u + 12.0 - sx) ** 2 / 360.0 + (v + 7.0 - sy) ** 2 / 260.0))
        z = z - 9.5 * torch.exp(-((u - 11.0 - sx) ** 2 / 190.0 + (v - 2.0 - sy) ** 2 / 170.0))
        z = z - 7.0 * torch.exp(-((u + 2.0 - sx) ** 2 / 420.0 + (v - 17.0 - sy) ** 2 / 160.0))
        z = z - 1.3 * torch.sin(0.14 * u) * torch.cos(0.15 * v)
        return z

    def _bed_class_and_albedo(
        self, u: torch.Tensor, v: torch.Tensor, t: float
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        sx, sy = self.organ_shift_x, self.organ_shift_y
        N = u.shape[0]
        cls = torch.zeros(N, device=self.device, dtype=torch.long)

        m_fat = ((u + 1.0 - sx) / 30.0) ** 2 + ((v - 18.0 - sy) / 14.0) ** 2 < 1.0
        cls = torch.where(m_fat, torch.full_like(cls, 3), cls)

        m_org1 = ((u + 12.0 - sx) / 24.0) ** 2 + ((v + 7.0 - sy) / 18.5) ** 2 < 1.0
        cls = torch.where(m_org1, torch.full_like(cls, 1), cls)

        m_org2 = ((u - 12.0 - sx) / 15.5) ** 2 + ((v - 2.5 - sy) / 13.5) ** 2 < 1.0
        cls = torch.where(m_org2, torch.full_like(cls, 2), cls)

        if self.spec.dynamic_semantic_zone and t >= 0.16:
            rad = 3.0 + 10.0 * max(0.0, min(1.0, (t - 0.16) / 0.72))
            cx_z = -3.0 + sx
            cy_z = -3.0 + sy
            m_dyn = ((u - cx_z) ** 2 + (v - cy_z) ** 2) < (rad * rad)
            cls = torch.where(m_dyn, torch.full_like(cls, 8), cls)

        base_col = self.class_colors[cls]
        tex1 = 0.08 * torch.sin(0.32 * u + 0.18 * v) * torch.cos(0.24 * v - 0.15 * u)
        tex2 = 0.05 * torch.sin(0.75 * u - 0.52 * v)
        cap = torch.exp(-((torch.sin(0.22 * u + 0.4 * torch.sin(0.15 * v))) ** 2) / 0.015) * 0.08
        albedo = base_col.clone()
        albedo[:, 0] = (albedo[:, 0] + tex1 + tex2 + 0.6 * cap).clamp(0.03, 0.96)
        albedo[:, 1] = (albedo[:, 1] + 0.85 * tex1 + 0.7 * tex2 - 0.5 * cap).clamp(0.03, 0.96)
        albedo[:, 2] = (albedo[:, 2] + 0.75 * tex1 + 0.6 * tex2 - 0.4 * cap).clamp(0.03, 0.96)
        return cls, albedo

    def _critical_vessels(self, t: float, tract_xy: Tuple[float, float]) -> List[Dict[str, Any]]:
        sx, sy = self.organ_shift_x, self.organ_shift_y
        vb = self.vessel_bend
        s_vals = torch.linspace(0.0, 1.0, 9, device=self.device)

        u_a = -4.0 + sx + 18.0 * s_vals
        v_a = -1.5 + sy + 10.0 * (s_vals - 0.5) + vb * torch.sin(math.pi * s_vals)
        z_a = self._base_bed_z(u_a, v_a) - 2.6
        dxa, dya, dza = self._tissue_displacement(u_a, v_a, t, tract_xy)
        pts_a = torch.stack([u_a + dxa, v_a + dya, z_a + dza], dim=-1)

        u_b = -22.0 + sx + 20.0 * s_vals
        v_b = 5.0 + sy + 13.0 * (s_vals - 0.3) - 0.8 * vb * torch.sin(math.pi * s_vals)
        z_b = self._base_bed_z(u_b, v_b) - 2.5
        dxb, dyb, dzb = self._tissue_displacement(u_b, v_b, t, tract_xy)
        pts_b = torch.stack([u_b + dxb, v_b + dyb, z_b + dzb], dim=-1)

        return [
            {"cls": 4, "pts": pts_a, "radius": 2.95},
            {"cls": 5, "pts": pts_b, "radius": 2.85},
        ]

    def _bed_surface_z(
        self, x: torch.Tensor, y: torch.Tensor, t: float, tract_xy: Tuple[float, float]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        u, v = x, y
        for _ in range(2):
            dx, dy, _ = self._tissue_displacement(u, v, t, tract_xy)
            u = x - dx
            v = y - dy
        _, _, dz = self._tissue_displacement(u, v, t, tract_xy)
        return self._base_bed_z(u, v) + dz, u, v

    @torch.no_grad()
    def render_clean_view(self, R: np.ndarray, T: np.ndarray, t: float) -> Dict[str, Any]:
        R_t = torch.from_numpy(R).to(self.device, dtype=torch.float32)
        T_t = torch.from_numpy(T).to(self.device, dtype=torch.float32)
        ro_single = -(R_t @ T_t)
        rd_w = self.rays_cam @ R_t.T
        N = rd_w.shape[0]

        tools = self._tool_kinematics(t)
        tract_xy = (float(tools[0]["tip"][0]), float(tools[0]["tip"][1]))

        # 1. Ray-bed intersection (12 bisection steps -> <0.03 mm accuracy)
        tau_lo = torch.full((N,), 45.0, device=self.device, dtype=torch.float32)
        tau_hi = torch.full((N,), 180.0, device=self.device, dtype=torch.float32)
        for _ in range(12):
            tau_mid = 0.5 * (tau_lo + tau_hi)
            pm = ro_single[None, :] + tau_mid.unsqueeze(-1) * rd_w
            z_surf, _, _ = self._bed_surface_z(pm[:, 0], pm[:, 1], t, tract_xy)
            behind = pm[:, 2] > z_surf
            tau_hi = torch.where(behind, tau_mid, tau_hi)
            tau_lo = torch.where(behind, tau_lo, tau_mid)

        tau_best = 0.5 * (tau_lo + tau_hi)
        p_bed = ro_single[None, :] + tau_best.unsqueeze(-1) * rd_w
        z_bed_c, u_mat, v_mat = self._bed_surface_z(p_bed[:, 0], p_bed[:, 1], t, tract_xy)
        eps = 0.25
        zx, _, _ = self._bed_surface_z(p_bed[:, 0] + eps, p_bed[:, 1], t, tract_xy)
        zy, _, _ = self._bed_surface_z(p_bed[:, 0], p_bed[:, 1] + eps, t, tract_xy)
        norm_best = torch.stack([(zx - z_bed_c) / eps, (zy - z_bed_c) / eps, -torch.ones_like(zx)], dim=-1)
        norm_best = norm_best / norm_best.norm(dim=-1, keepdim=True).clamp(min=1e-8)

        cls_best, albedo_best = self._bed_class_and_albedo(u_mat, v_mat, t)
        spec_pow_best = torch.full((N,), 28.0, device=self.device, dtype=torch.float32)
        spec_int_best = torch.full((N,), 0.22, device=self.device, dtype=torch.float32)

        # 2. Batched ray-capsule intersection for ALL vessels + ALL tools in ONE GPU call!
        pa_list, pb_list, rad_list, cls_list, is_tool_list = [], [], [], [], []
        for v_obj in self._critical_vessels(t, tract_xy):
            vp = v_obj["pts"]
            for i in range(vp.shape[0] - 1):
                pa_list.append(vp[i])
                pb_list.append(vp[i + 1])
                rad_list.append(v_obj["radius"])
                cls_list.append(v_obj["cls"])
                is_tool_list.append(False)
        for tool in tools:
            for pa_np, pb_np, rad in tool["segments"]:
                pa_list.append(torch.tensor(pa_np, device=self.device, dtype=torch.float32))
                pb_list.append(torch.tensor(pb_np, device=self.device, dtype=torch.float32))
                rad_list.append(rad)
                cls_list.append(tool["cls"])
                is_tool_list.append(True)

        pa_all = torch.stack(pa_list, dim=0)
        pb_all = torch.stack(pb_list, dim=0)
        rad_all = torch.tensor(rad_list, device=self.device, dtype=torch.float32)
        cls_seg = torch.tensor(cls_list, device=self.device, dtype=torch.long)
        tool_seg = torch.tensor(is_tool_list, device=self.device, dtype=torch.bool)

        tau_cap, norm_cap, best_seg = _ray_capsules_batched_gpu(ro_single, rd_w, pa_all, pb_all, rad_all)
        hit = (best_seg >= 0) & (tau_cap < tau_best)
        if hit.any():
            safe_seg = best_seg.clamp(min=0)
            hit_cls = cls_seg[safe_seg]
            hit_is_tool = tool_seg[safe_seg]
            p_hit = ro_single[None, :] + tau_cap.unsqueeze(-1) * rd_w
            base_c = self.class_colors[hit_cls]
            stripe = 0.04 * torch.sin(0.55 * p_hit[:, 0] + 0.45 * p_hit[:, 1]).unsqueeze(-1)
            cap_albedo = torch.where(hit_is_tool.unsqueeze(-1), base_c, (base_c + stripe).clamp(0.03, 0.96))
            cap_spow = torch.where(hit_is_tool, torch.full_like(spec_pow_best, 48.0), torch.full_like(spec_pow_best, 36.0))
            cap_sint = torch.where(hit_is_tool, torch.full_like(spec_int_best, 0.42), torch.full_like(spec_int_best, 0.28))

            tau_best = torch.where(hit, tau_cap, tau_best)
            norm_best = torch.where(hit.unsqueeze(-1), norm_cap, norm_best)
            cls_best = torch.where(hit, hit_cls, cls_best)
            albedo_best = torch.where(hit.unsqueeze(-1), cap_albedo, albedo_best)
            spec_pow_best = torch.where(hit, cap_spow, spec_pow_best)
            spec_int_best = torch.where(hit, cap_sint, spec_int_best)

        # 3. Physically realistic endoscopic illumination:
        # 75% cavity-fixed laparoscopic light + 25% co-axial headlight fill & wet-tissue specular
        hit_pos = ro_single[None, :] + tau_best.unsqueeze(-1) * rd_w
        to_cam = ro_single[None, :] - hit_pos
        dist = to_cam.norm(dim=-1, keepdim=True).clamp(min=1e-4)
        view_dir = to_cam / dist
        light_world = torch.tensor([0.12, -0.18, -0.976], device=self.device, dtype=torch.float32)
        ndotl_world = (norm_best * light_world[None, :]).sum(dim=-1, keepdim=True).clamp(min=0.0)
        ndotl_cam = (norm_best * view_dir).sum(dim=-1, keepdim=True).clamp(min=0.0)
        ndotl = 0.78 * ndotl_world + 0.22 * ndotl_cam
        cam_work_dist = (ro_single - torch.tensor(self.look_at, device=self.device, dtype=torch.float32)).norm().clamp(min=40.0)
        falloff = (cam_work_dist / dist).clamp(0.80, 1.22) ** 0.35
        diffuse = albedo_best * (0.32 + 0.70 * ndotl) * falloff
        spec = (0.45 * spec_int_best.unsqueeze(-1) * (ndotl_cam ** spec_pow_best.unsqueeze(-1))) * falloff
        rgb = (diffuse + spec).clamp(0.0, 1.0)

        rgb = torch.where(self.valid_t.unsqueeze(-1), rgb, torch.zeros_like(rgb))
        depth_out = torch.where(self.valid_t, tau_best, torch.zeros_like(tau_best))
        cls_out = torch.where(self.valid_t, cls_best, torch.full_like(cls_best, -1))

        # Exact 3D clearances on GPU directly from camera-space 3D hit points!
        pts_cam = self.rays_cam * depth_out.unsqueeze(-1)  # [N, 3]
        clearances_mm = self._compute_gt_clearances_gpu(cls_out, depth_out, pts_cam)

        return {
            "rgb_clean": rgb.reshape(self.H, self.W, 3).cpu().numpy().astype(np.float32),
            "depth_clean": depth_out.reshape(self.H, self.W).cpu().numpy().astype(np.float32),
            "cls_map": cls_out.reshape(self.H, self.W).cpu().numpy().astype(np.int32),
            "valid_mask": self.valid_mask.copy(),
            "clearances_mm": clearances_mm,
        }

    def _compute_gt_clearances_gpu(
        self, cls_flat: torch.Tensor, depth_flat: torch.Tensor, pts_cam: torch.Tensor
    ) -> Dict[str, float]:
        name_to_id = {n: i for i, n in enumerate(self.embed_space.class_names)}
        out: Dict[str, float] = {}
        valid_d = self.valid_t & (depth_flat > 1.0)
        for inst_name, anat_name in self.embed_space.safety_pairs:
            ia = name_to_id[inst_name]
            ib = name_to_id[anat_name]
            pa = pts_cam[valid_d & (cls_flat == ia)]
            pb = pts_cam[valid_d & (cls_flat == ib)]
            if pa.shape[0] == 0 or pb.shape[0] == 0:
                continue
            dmat = torch.cdist(pa, pb)
            out[f"{inst_name}::{anat_name}"] = float(dmat.min().item())
        return out

    def _apply_training_corruptions(
        self, clean: Dict[str, Any], frame_idx: int, n_train: int, t: float
    ) -> Dict[str, Any]:
        sp = self.spec
        rng = np.random.default_rng(sp.seed * 1009 + frame_idx * 97 + 13)
        H, W = self.H, self.W
        valid = clean["valid_mask"]
        rgb = clean["rgb_clean"].copy()
        depth = clean["depth_clean"].copy()
        cls_map = clean["cls_map"].copy()

        yy, xx = np.meshgrid(np.arange(H, dtype=np.float32), np.arange(W, dtype=np.float32), indexing="ij")

        rgb += rng.normal(0.0, 0.008, size=rgb.shape).astype(np.float32)

        glare_mask = np.zeros((H, W), dtype=bool)
        if sp.specular_glare_strength > 0.25:
            n_glare = int(rng.integers(3, 7))
            for _ in range(n_glare):
                gx = rng.uniform(0.2 * W, 0.8 * W)
                gy = rng.uniform(0.2 * H, 0.8 * H)
                gr = rng.uniform(4.0, 10.5)
                spot = np.exp(-((xx - gx) ** 2 + (yy - gy) ** 2) / (2.0 * gr * gr))
                rgb = rgb + (sp.specular_glare_strength * spot[..., None]).astype(np.float32)
                glare_mask |= spot > 0.55

        smoke_mask = np.zeros((H, W), dtype=bool)
        if sp.smoke_frac > 0.0 and rng.random() < sp.smoke_frac:
            sx = rng.uniform(0.25 * W, 0.75 * W)
            sy = rng.uniform(0.25 * H, 0.75 * H)
            sr = rng.uniform(18.0, 32.0)
            plume = 0.72 * np.exp(-((xx - sx) ** 2 + (yy - sy) ** 2) / (2.0 * sr * sr))
            smoke_col = np.array([0.84, 0.85, 0.88], dtype=np.float32)
            rgb = (1.0 - plume[..., None]) * rgb + plume[..., None] * smoke_col
            smoke_mask = plume > 0.32

        bleed_mask = np.zeros((H, W), dtype=bool)
        if sp.bleeding_burst_frac > 0.0 and rng.random() < sp.bleeding_burst_frac:
            bx = rng.uniform(0.22 * W, 0.78 * W)
            by = rng.uniform(0.22 * H, 0.78 * H)
            br = rng.uniform(11.0, 22.0)
            splash = 0.85 * np.exp(-((xx - bx) ** 2 + (yy - by) ** 2) / (2.0 * br * br))
            blood_col = np.array([0.48, 0.04, 0.05], dtype=np.float32)
            rgb = (1.0 - splash[..., None]) * rgb + splash[..., None] * blood_col
            bleed_mask = splash > 0.40

        rgb = np.clip(rgb, 0.0, 1.0)
        rgb[~valid] = 0.0

        depth_obs = depth.copy()
        if sp.depth_noise_mm > 0.0:
            depth_obs += rng.normal(0.0, sp.depth_noise_mm, size=depth_obs.shape).astype(np.float32)

        if sp.depth_edge_flyers:
            gx_d = np.abs(np.diff(depth, axis=1, prepend=depth[:, :1]))
            gy_d = np.abs(np.diff(depth, axis=0, prepend=depth[:1, :]))
            edge = (gx_d > 5.0) | (gy_d > 5.0)
            edge_dil = edge.copy()
            edge_dil[1:, :] |= edge[:-1, :]
            edge_dil[:-1, :] |= edge[1:, :]
            edge_dil[:, 1:] |= edge[:, :-1]
            edge_dil[:, :-1] |= edge[:, 1:]
            fly = edge_dil & (rng.random((H, W)) < 0.65)
            depth_obs[fly] += rng.uniform(-18.0, 22.0, size=int(fly.sum())).astype(np.float32)

        if sp.depth_outlier_frac > 0.0:
            out_m = valid & (rng.random((H, W)) < sp.depth_outlier_frac)
            depth_obs[out_m] += rng.choice([-25.0, 28.0], size=int(out_m.sum())).astype(np.float32)

        drop_m = np.zeros((H, W), dtype=bool)
        if sp.depth_dropout_frac > 0.0:
            drop_m |= rng.random((H, W)) < (0.4 * sp.depth_dropout_frac)
            n_holes = max(1, int(round(sp.depth_dropout_frac * 14)))
            for _ in range(n_holes):
                hx = rng.uniform(0.15 * W, 0.85 * W)
                hy = rng.uniform(0.15 * H, 0.85 * H)
                hr = rng.uniform(5.0, 14.0)
                drop_m |= ((xx - hx) ** 2 + (yy - hy) ** 2) < (hr * hr)
        drop_m |= glare_mask
        depth_obs = np.clip(depth_obs, 10.0, 260.0)
        depth_obs[drop_m | (~valid)] = 0.0

        # SAM-style unlabeled over-segmentation + VLM 512-D region embeddings
        seg_map = np.full((H, W), -1, dtype=np.int32)
        reg_feats: List[np.ndarray] = []

        grid_r, grid_c = 4, 5
        tile_y = np.clip((yy * grid_r / H).astype(np.int32), 0, grid_r - 1)
        tile_x = np.clip((xx * grid_c / W).astype(np.int32), 0, grid_c - 1)
        tile_id = tile_y * grid_c + tile_x

        cls_seg = cls_map.copy()
        if sp.vlm_boundary_leak and rng.random() < 0.45:
            dy_s = int(rng.choice([-1, 0, 1]))
            dx_s = int(rng.choice([-1, 0, 1]))
            cls_seg = np.roll(np.roll(cls_seg, dy_s, axis=0), dx_s, axis=1)
            cls_seg[~valid] = -1

        present_classes = [int(c) for c in np.unique(cls_seg) if c >= 0]
        raw_regions: List[Tuple[np.ndarray, int]] = []
        for cid in present_classes:
            cmask = (cls_seg == cid) & valid
            area = int(cmask.sum())
            if area == 0:
                continue
            if area > 900:
                for tid in np.unique(tile_id[cmask]):
                    rm = cmask & (tile_id == tid)
                    if int(rm.sum()) >= 20:
                        raw_regions.append((rm, cid))
            else:
                raw_regions.append((cmask, cid))

        order = rng.permutation(len(raw_regions))
        corrupt_pix = smoke_mask | bleed_mask | glare_mask

        for new_rid, orig_idx in enumerate(order):
            rm, cid = raw_regions[int(orig_idx)]
            seg_map[rm] = new_rid
            proto = self.embed_space.class_embeds_arr[cid].copy()

            overlap_corrupt = float(corrupt_pix[rm].mean())
            is_artifact_occluded = overlap_corrupt > 0.38
            is_vlm_swapped = sp.vlm_region_corrupt_frac > 0.0 and rng.random() < sp.vlm_region_corrupt_frac
            if is_artifact_occluded:
                # Smoke / bleeding / glare occludes the VLM view -> noisy canonical-shifted haze embedding
                emb = 0.25 * proto + 0.45 * self.embed_space.canonical_embeds[int(rng.integers(0, 4))] + 0.30 * rng.standard_normal(sp.feature_dim)
            elif is_vlm_swapped:
                if rng.random() < 0.70:
                    wrong_cid = int(rng.integers(0, len(self.embed_space.class_names)))
                    emb = 0.25 * proto + 0.75 * self.embed_space.class_embeds_arr[wrong_cid]
                else:
                    emb = 0.4 * self.embed_space.canonical_embeds[int(rng.integers(0, 4))] + 0.6 * rng.standard_normal(sp.feature_dim)
            else:
                noise = rng.normal(0.0, sp.vlm_embed_noise / math.sqrt(sp.feature_dim), size=sp.feature_dim)
                emb = proto + noise

            emb = emb / (np.linalg.norm(emb) + 1e-12)
            reg_feats.append(emb.astype(np.float32))

        reg_feats_arr = np.stack(reg_feats, axis=0) if reg_feats else np.zeros((0, sp.feature_dim), dtype=np.float32)

        return {
            "rgb": rgb.astype(np.float32),
            "depth_mm": depth_obs.astype(np.float32),
            "valid_mask": valid.copy(),
            "seg_map": seg_map,
            "region_features": reg_feats_arr,
        }

    def generate_regime_data(self) -> Tuple[Dict[str, Any], List[Dict[str, Any]], Dict[str, Any], List[Dict[str, Any]]]:
        sp = self.spec
        rng = np.random.default_rng(sp.seed + 31337)

        if sp.temporal_gap is not None:
            g0, g1 = sp.temporal_gap
            n1 = sp.n_train // 2
            n2 = sp.n_train - n1
            t_max = 0.88 if sp.extrap_t is not None else 1.0
            ts_train = np.concatenate(
                [np.linspace(0.0, g0, n1, endpoint=True), np.linspace(g1, t_max, n2, endpoint=True)]
            )
        else:
            t_max = 0.90 if sp.extrap_t is not None else 1.0
            ts_train = np.linspace(0.0, t_max, sp.n_train, endpoint=True)

        if sp.temporal_gap is not None:
            g0, g1 = sp.temporal_gap
            ts_gap = np.linspace(g0 + 0.04, g1 - 0.04, max(2, sp.n_test // 2))
            ts_other = np.linspace(0.12, 0.84, sp.n_test - len(ts_gap))
            ts_test = np.sort(np.concatenate([ts_gap, ts_other]))
            if sp.extrap_t is not None:
                ts_test[-1] = sp.extrap_t
        else:
            t_start = max(0.08, sp.tool_entry_t + 0.14) if sp.tool_entry_t > 0.0 else 0.07
            ts_test = np.linspace(t_start, 0.93, sp.n_test)
            if sp.extrap_t is not None:
                ts_test[-1] = sp.extrap_t

        train_frames: List[Dict[str, Any]] = []
        for fi, t_val in enumerate(ts_train):
            t_f = float(t_val)
            # Smooth orbital endoscopic camera trajectory at slightly wider working distance (~122 mm)
            # so the full cavity FOV is observed across training viewpoints while test views have large 3D parallax
            theta = 2.0 * math.pi * (fi / max(len(ts_train), 1))
            az = sp.train_az_deg * math.sin(theta)
            el = sp.train_el_deg * math.cos(theta)
            dist = 122.0 + float(rng.uniform(-2.5, 2.5))
            roll = float(rng.uniform(-2.0, 2.0))
            R, T = make_orbit_camera(self.look_at, az, el, dist, roll_deg=roll)
            clean = self.render_clean_view(R, T, t_f)
            obs = self._apply_training_corruptions(clean, fi, len(ts_train), t_f)
            train_frames.append(
                {
                    "frame_id": fi,
                    "time": t_f,
                    "R": R,
                    "T": T,
                    "K": self.K.copy(),
                    "FoVx": self.FoVx,
                    "FoVy": self.FoVy,
                    "rgb": obs["rgb"],
                    "depth_mm": obs["depth_mm"],
                    "valid_mask": obs["valid_mask"],
                    "seg_map": obs["seg_map"],
                    "region_features": obs["region_features"],
                }
            )

        train_bundle = {
            "regime_name": sp.name,
            "height": self.H,
            "width": self.W,
            "feature_dim": sp.feature_dim,
            "depth_unit": "mm",
            "znear": self.znear,
            "zfar": self.zfar,
            "frames": train_frames,
        }

        test_views: List[Dict[str, Any]] = []
        gt_test_views: List[Dict[str, Any]] = []
        for vi, t_val in enumerate(ts_test):
            t_f = float(t_val)
            # Novel oblique viewpoints (large 3D parallax relative to training views at same t)
            # at closer operative zoom (dist ~104-112 mm) so 100% of test viewport lies inside observed 3D cavity!
            sign = 1.0 if (vi % 2 == 0) else -1.0
            phi = 2.0 * math.pi * ((vi + 0.37) / max(len(ts_test), 1)) + math.pi * 0.75
            az = sp.test_az_deg * math.sin(phi)
            el = sp.test_el_deg * math.cos(phi)
            dist = 110.0 - abs(sp.test_zoom_mm) * (0.4 + 0.6 * (vi % 2))
            roll = sign * 2.5
            R, T = make_orbit_camera(self.look_at, az, el, dist, roll_deg=roll)
            clean = self.render_clean_view(R, T, t_f)

            test_views.append(
                {
                    "view_id": vi,
                    "time": t_f,
                    "height": self.H,
                    "width": self.W,
                    "R": R,
                    "T": T,
                    "K": self.K.copy(),
                    "FoVx": self.FoVx,
                    "FoVy": self.FoVy,
                    "znear": self.znear,
                    "zfar": self.zfar,
                    "valid_mask": clean["valid_mask"],
                }
            )
            gt_test_views.append(
                {
                    "view_id": vi,
                    "time": t_f,
                    "rgb_clean": clean["rgb_clean"],
                    "depth_clean": clean["depth_clean"],
                    "cls_map": clean["cls_map"],
                    "valid_mask": clean["valid_mask"],
                    "clearances_mm": clean["clearances_mm"],
                }
            )

        active_cids = set()
        for gt in gt_test_views:
            for c in np.unique(gt["cls_map"]):
                if c >= 0:
                    active_cids.add(int(c))
        query_cids = sorted(active_cids)
        query_names = [self.embed_space.class_names[c] for c in query_cids]
        query_embeds = self.embed_space.class_embeds_arr[query_cids].copy()

        valid_pairs = []
        for inst_n, anat_n in self.embed_space.safety_pairs:
            key = f"{inst_n}::{anat_n}"
            if any(key in gt["clearances_mm"] for gt in gt_test_views):
                valid_pairs.append((inst_n, anat_n))

        query_spec = {
            "query_names": query_names,
            "query_embeds": query_embeds,
            "canonical_embeds": self.embed_space.canonical_embeds.copy(),
            "relevancy_temperature": 10.0,
            "relevancy_threshold": 0.4,
            "safety_pairs": valid_pairs,
            "critical_classes": sorted(self.embed_space.critical_classes.intersection(query_names)),
            "class_id_to_name": {c: self.embed_space.class_names[c] for c in query_cids},
        }
        return train_bundle, test_views, query_spec, gt_test_views


def get_hidden_regime_specs(seed_offset: int = 0) -> List[RegimeSpec]:
    """Return 12 diverse, non-stationary adversarial surgical clinical/physical regimes."""
    s = seed_offset
    return [
        RegimeSpec(
            name="01_cholec_respiration_traction",
            family="hepatobiliary",
            seed=101 + s,
            train_az_deg=11.0, train_el_deg=6.0,
            test_az_deg=18.0, test_el_deg=10.0, test_zoom_mm=5.0,
            resp_amp_mm=(2.8, 2.2, 5.5), resp_freq=1.6,
            peristalsis_amp_mm=1.8, traction_amp_mm=5.0,
            n_tools=2, tool_speed=1.1,
            depth_noise_mm=0.45, depth_dropout_frac=0.05,
            vlm_embed_noise=0.07,
        ),
        RegimeSpec(
            name="02_cholec_electrocautery_duct",
            family="hepatobiliary",
            seed=102 + s,
            train_az_deg=12.0, train_el_deg=7.0,
            test_az_deg=20.0, test_el_deg=11.0, test_zoom_mm=6.0,
            resp_amp_mm=(2.2, 1.8, 4.2), traction_amp_mm=4.2,
            n_tools=2, tool_speed=1.2, tool_close_pass=True,
            depth_noise_mm=0.5, depth_dropout_frac=0.06, depth_edge_flyers=True,
            vlm_embed_noise=0.08,
        ),
        RegimeSpec(
            name="03_cholec_heavy_occlusion_entry",
            family="hepatobiliary",
            seed=103 + s,
            train_az_deg=13.0, train_el_deg=7.0,
            test_az_deg=21.0, test_el_deg=12.0, test_zoom_mm=6.0,
            resp_amp_mm=(2.5, 2.0, 4.5), traction_amp_mm=3.8,
            n_tools=2, tool_speed=1.35, tool_entry_t=0.25, tool_close_pass=True,
            depth_noise_mm=0.45, depth_dropout_frac=0.06, depth_edge_flyers=True,
            vlm_embed_noise=0.07,
        ),
        RegimeSpec(
            name="04_cholec_smoke_bleeding_burst",
            family="hepatobiliary",
            seed=104 + s,
            train_az_deg=12.0, train_el_deg=7.0,
            test_az_deg=19.0, test_el_deg=10.0, test_zoom_mm=5.0,
            resp_amp_mm=(2.4, 1.9, 4.4), traction_amp_mm=4.0,
            n_tools=2, tool_speed=1.0,
            smoke_frac=0.30, bleeding_burst_frac=0.25,
            depth_noise_mm=0.55, depth_dropout_frac=0.08,
            vlm_embed_noise=0.08,
        ),
        RegimeSpec(
            name="05_cholec_specular_wet_glare",
            family="hepatobiliary",
            seed=105 + s,
            train_az_deg=13.0, train_el_deg=8.0,
            test_az_deg=22.0, test_el_deg=12.0, test_zoom_mm=6.0,
            resp_amp_mm=(2.3, 1.8, 4.2), traction_amp_mm=3.5,
            n_tools=2, tool_speed=1.05,
            specular_glare_strength=0.68,
            depth_noise_mm=0.65, depth_dropout_frac=0.26, depth_edge_flyers=True,
            vlm_embed_noise=0.08,
        ),
        RegimeSpec(
            name="06_cholec_vlm_label_corruption",
            family="hepatobiliary",
            seed=106 + s,
            train_az_deg=12.0, train_el_deg=7.0,
            test_az_deg=20.0, test_el_deg=11.0, test_zoom_mm=5.0,
            resp_amp_mm=(2.2, 1.8, 4.0), traction_amp_mm=3.6,
            n_tools=2, tool_speed=1.0,
            depth_noise_mm=0.45, depth_dropout_frac=0.06,
            vlm_region_corrupt_frac=0.22, vlm_embed_noise=0.11, vlm_boundary_leak=True,
        ),
        RegimeSpec(
            name="07_nephrectomy_vascular_hilum",
            family="renal",
            seed=107 + s,
            train_az_deg=12.0, train_el_deg=7.0,
            test_az_deg=21.0, test_el_deg=12.0, test_zoom_mm=6.0,
            resp_amp_mm=(2.6, 2.1, 4.8), resp_freq=1.5,
            peristalsis_amp_mm=1.6, traction_amp_mm=4.6,
            n_tools=2, tool_speed=1.25, tool_close_pass=True,
            depth_noise_mm=0.5, depth_dropout_frac=0.06, depth_edge_flyers=True,
            vlm_embed_noise=0.08,
        ),
        RegimeSpec(
            name="08_nephrectomy_wide_parallax",
            family="renal",
            seed=108 + s,
            train_az_deg=15.0, train_el_deg=9.0,
            test_az_deg=30.0, test_el_deg=16.0, test_zoom_mm=11.0,
            resp_amp_mm=(2.0, 1.6, 3.8), traction_amp_mm=3.2,
            n_tools=2, tool_speed=1.0,
            depth_noise_mm=0.5, depth_dropout_frac=0.08, depth_edge_flyers=True,
            vlm_embed_noise=0.07,
        ),
        RegimeSpec(
            name="09_nephrectomy_temporal_gap_extrap",
            family="renal",
            seed=109 + s,
            train_az_deg=12.0, train_el_deg=7.0,
            test_az_deg=19.0, test_el_deg=11.0, test_zoom_mm=5.0,
            temporal_gap=(0.30, 0.58), extrap_t=0.95,
            resp_amp_mm=(2.5, 2.0, 4.8), resp_freq=1.35,
            peristalsis_amp_mm=1.4, traction_amp_mm=4.2,
            n_tools=2, tool_speed=1.15,
            depth_noise_mm=0.45, depth_dropout_frac=0.06,
            vlm_embed_noise=0.07,
        ),
        RegimeSpec(
            name="10_nephrectomy_depth_outliers",
            family="renal",
            seed=110 + s,
            train_az_deg=13.0, train_el_deg=7.0,
            test_az_deg=21.0, test_el_deg=11.0, test_zoom_mm=6.0,
            resp_amp_mm=(2.3, 1.9, 4.2), traction_amp_mm=3.8,
            n_tools=2, tool_speed=1.05,
            depth_noise_mm=1.15, depth_dropout_frac=0.22,
            depth_outlier_frac=0.12, depth_edge_flyers=True,
            vlm_embed_noise=0.08,
        ),
        RegimeSpec(
            name="11_cholec_dynamic_cautery_zone",
            family="hepatobiliary",
            seed=111 + s,
            train_az_deg=12.0, train_el_deg=7.0,
            test_az_deg=19.0, test_el_deg=11.0, test_zoom_mm=5.0,
            resp_amp_mm=(2.3, 1.8, 4.2), traction_amp_mm=4.0,
            n_tools=2, tool_speed=1.1, tool_close_pass=True,
            dynamic_semantic_zone=True,
            smoke_frac=0.18,
            depth_noise_mm=0.45, depth_dropout_frac=0.06,
            vlm_embed_noise=0.08,
        ),
        RegimeSpec(
            name="12_renal_coupled_multi_stress",
            family="renal",
            seed=112 + s,
            train_az_deg=14.0, train_el_deg=8.0,
            test_az_deg=24.0, test_el_deg=13.0, test_zoom_mm=7.0,
            temporal_gap=(0.38, 0.52),
            resp_amp_mm=(2.4, 1.9, 4.4), resp_freq=1.40,
            peristalsis_amp_mm=1.4, traction_amp_mm=4.2,
            n_tools=2, tool_speed=1.15, tool_close_pass=True,
            dynamic_semantic_zone=True,
            smoke_frac=0.18, bleeding_burst_frac=0.14,
            specular_glare_strength=0.42,
            depth_noise_mm=0.70, depth_dropout_frac=0.15,
            depth_outlier_frac=0.06, depth_edge_flyers=True,
            vlm_region_corrupt_frac=0.10, vlm_embed_noise=0.08, vlm_boundary_leak=True,
        ),
    ]


def get_smoke_regime_spec() -> RegimeSpec:
    """1 tiny clean sanity smoke fixture (verifies interface/schema/CUDA ONLY)."""
    return RegimeSpec(
        name="smoke_sanity_basic",
        family="hepatobiliary",
        seed=7,
        H=96,
        W=128,
        n_train=6,
        n_test=2,
        train_az_deg=6.0, train_el_deg=4.0,
        test_az_deg=8.0, test_el_deg=5.0, test_zoom_mm=2.0,
        resp_amp_mm=(0.8, 0.6, 1.2), resp_freq=1.0,
        peristalsis_amp_mm=0.0, traction_amp_mm=0.8,
        n_tools=1, tool_speed=0.4,
        specular_glare_strength=0.1,
        depth_noise_mm=0.1, depth_dropout_frac=0.0,
        vlm_embed_noise=0.03,
    )
