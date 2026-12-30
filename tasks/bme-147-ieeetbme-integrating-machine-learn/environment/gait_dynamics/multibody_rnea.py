"""Exact 23-DOF 3D musculoskeletal multibody dynamics, smooth Hunt-Crossley
foot-ground contact, 3D joint reaction loads, and lower-limb muscle geometry.

Built directly from the anatomical parameters in ``models/gait23_musculoskeletal.osim``.
"""

from __future__ import annotations

import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from typing import Dict, List, Tuple

import casadi as ca
import numpy as np

from gait_dynamics.direct_collocation.muscle_model import (
    DeGrooteFregly2016MuscleModel,
)

GRAVITY = 9.80665
REF_HEIGHT_M = 1.70

JOINTS_23: List[str] = [
    "pelvis_tilt",
    "pelvis_list",
    "pelvis_rotation",
    "pelvis_tx",
    "pelvis_ty",
    "pelvis_tz",
    "hip_flexion_l",
    "hip_adduction_l",
    "hip_rotation_l",
    "hip_flexion_r",
    "hip_adduction_r",
    "hip_rotation_r",
    "knee_angle_l",
    "knee_angle_r",
    "ankle_angle_l",
    "ankle_angle_r",
    "subtalar_angle_l",
    "subtalar_angle_r",
    "mtp_angle_l",
    "mtp_angle_r",
    "lumbar_extension",
    "lumbar_bending",
    "lumbar_rotation",
]
JOINT_INDEX: Dict[str, int] = {name: i for i, name in enumerate(JOINTS_23)}
TRANSLATIONAL_JOINTS = ("pelvis_tx", "pelvis_ty", "pelvis_tz")
PELVIS_JOINTS = JOINTS_23[:6]
LOWER_LIMB_DOFS_6 = (
    "hip_flexion",
    "hip_adduction",
    "hip_rotation",
    "knee_angle",
    "ankle_angle",
    "subtalar_angle",
)
EVAL_MOMENT_NAMES = (
    "ankle_angle",
    "subtalar_angle",
    "knee_angle",
    "knee_adduction_moment",
    "hip_adduction",
    "hip_flexion",
    "hip_rotation",
    "lumbar_bending",
    "lumbar_extension",
    "lumbar_rotation",
)

# 12 foot-ground contact spheres (6 per foot: 4 on calcaneus, 2 on toes)
REFERENCE_CONTACT_SPHERES = [
    ("s1_r", "calcn_r", 0.032, np.array([0.00190116, -0.01, -0.01382630])),
    ("s2_r", "calcn_r", 0.032, np.array([0.14838640, -0.01, -0.02871342])),
    ("s3_r", "calcn_r", 0.032, np.array([0.13300117, -0.01, 0.05163625])),
    ("s4_r", "calcn_r", 0.032, np.array([0.06623467, -0.01, -0.00363584])),
    ("s5_r", "toes_r", 0.032, np.array([0.06000000, -0.01, -0.01876031])),
    ("s6_r", "toes_r", 0.032, np.array([0.04500000, -0.01, 0.06185696])),
    ("s1_l", "calcn_l", 0.032, np.array([0.00190116, -0.01, 0.01382630])),
    ("s2_l", "calcn_l", 0.032, np.array([0.14838640, -0.01, 0.02871342])),
    ("s3_l", "calcn_l", 0.032, np.array([0.13300117, -0.01, -0.05163625])),
    ("s4_l", "calcn_l", 0.032, np.array([0.06623467, -0.01, 0.00363584])),
    ("s5_l", "toes_l", 0.032, np.array([0.06000000, -0.01, 0.01876031])),
    ("s6_l", "toes_l", 0.032, np.array([0.04500000, -0.01, -0.06185696])),
]

CONTACT_DEFAULTS = {
    "stiffness": 1.0e6,
    "dissipation": 2.0,
    "mu_s": 0.8,
    "mu_d": 0.8,
    "mu_v": 0.5,
    "v_t": 0.2,
}

# Anatomical marker subset tracked for gait events, foot refinement, and COP
MARKER_SPECS = [
    ("C7", "torso"),
    ("r.ASIS", "pelvis"),
    ("L.ASIS", "pelvis"),
    ("r.PSIS", "pelvis"),
    ("L.PSIS", "pelvis"),
    ("R_HJC", "femur_r"),
    ("L_HJC", "femur_l"),
    ("r_knee", "femur_r"),
    ("r_mknee", "femur_r"),
    ("L_knee", "femur_l"),
    ("L_mknee", "femur_l"),
    ("r_ankle", "tibia_r"),
    ("r_mankle", "tibia_r"),
    ("L_ankle", "tibia_l"),
    ("L_mankle", "tibia_l"),
    ("r_calc", "calcn_r"),
    ("r_toe", "calcn_r"),
    ("r_5meta", "calcn_r"),
    ("L_calc", "calcn_l"),
    ("L_toe", "calcn_l"),
    ("L_5meta", "calcn_l"),
]

# 18 lower-limb functional muscle groups mapped directly to OSIM muscle entries
# Each entry: (group_name, osim_prefixes, r_base[6], r_slope[6], spans_joint[ankle, knee, hip], comp_cos[ankle, knee, hip])
# DOFs order: [hip_flex, hip_add, hip_rot, knee_angle, ankle_angle, subtalar_angle]
# Sign convention: positive moment arm r_j means positive muscle tension produces +tau_j
# Note: knee_angle > 0 is flexion -> knee flexors have +r_knee, knee extensors (quads) have -r_knee.
# Ankle_angle > 0 is dorsiflexion -> dorsiflexors have +r_ankle, plantarflexors have -r_ankle.
MUSCLE_GROUP_SPECS = [
    # (name, osim_names_no_side, base_moment_arms_m (6,), q_dep_slope (6,), axial_comp_cos (ankle, knee, hip))
    ("glmax", ["glmax1", "glmax2", "glmax3"], [-0.068, -0.015, -0.022, 0.0, 0.0, 0.0], [0.012, 0.0, 0.0, 0.0, 0.0, 0.0], (0.0, 0.0, 0.88)),
    ("glmed_ant", ["glmed1", "glmin1"], [0.018, -0.048, 0.020, 0.0, 0.0, 0.0], [0.0, 0.008, 0.0, 0.0, 0.0, 0.0], (0.0, 0.0, 0.92)),
    ("glmed_post", ["glmed2", "glmed3", "glmin2", "glmin3"], [-0.028, -0.044, -0.026, 0.0, 0.0, 0.0], [0.0, 0.006, 0.0, 0.0, 0.0, 0.0], (0.0, 0.0, 0.92)),
    ("iliopsoas", ["iliacus", "psoas"], [0.052, 0.008, -0.008, 0.0, 0.0, 0.0], [-0.010, 0.0, 0.0, 0.0, 0.0, 0.0], (0.0, 0.0, 0.90)),
    ("addlong", ["addlong", "addbrev"], [0.028, 0.058, 0.012, 0.0, 0.0, 0.0], [-0.012, -0.008, 0.0, 0.0, 0.0, 0.0], (0.0, 0.0, 0.82)),
    ("addmag", ["addmagDist", "addmagIsch", "addmagMid", "addmagProx"], [-0.042, 0.062, -0.010, 0.0, 0.0, 0.0], [0.010, -0.006, 0.0, 0.0, 0.0, 0.0], (0.0, 0.0, 0.85)),
    ("piri", ["piri"], [-0.018, -0.024, -0.036, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0], (0.0, 0.0, 0.78)),
    ("tfl", ["tfl", "sart"], [0.044, -0.034, 0.024, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0], (0.0, 0.0, 0.86)),
    ("recfem", ["recfem"], [0.048, -0.012, 0.006, -0.046, 0.0, 0.0], [-0.008, 0.0, 0.0, 0.008, 0.0, 0.0], (0.0, 0.94, 0.92)),
    ("vasti", ["vasint", "vaslat", "vasmed"], [0.0, 0.0, 0.0, -0.044, 0.0, 0.0], [0.0, 0.0, 0.0, 0.008, 0.0, 0.0], (0.0, 0.95, 0.0)),
    ("hamstrings_med", ["semimem", "semiten", "grac"], [-0.062, 0.022, 0.016, 0.042, 0.0, 0.0], [0.010, 0.0, 0.0, -0.006, 0.0, 0.0], (0.0, 0.94, 0.94)),
    ("bflh", ["bflh"], [-0.064, 0.012, -0.020, 0.038, 0.0, 0.0], [0.010, 0.0, 0.0, -0.006, 0.0, 0.0], (0.0, 0.94, 0.94)),
    ("bfsh", ["bfsh"], [0.0, 0.0, 0.0, 0.036, 0.0, 0.0], [0.0, 0.0, 0.0, -0.005, 0.0, 0.0], (0.0, 0.92, 0.0)),
    ("gasmed", ["gasmed"], [0.0, 0.0, 0.0, 0.032, -0.046, 0.014], [0.0, 0.0, 0.0, -0.005, 0.006, 0.0], (0.96, 0.95, 0.0)),
    ("gaslat", ["gaslat"], [0.0, 0.0, 0.0, 0.030, -0.045, -0.010], [0.0, 0.0, 0.0, -0.005, 0.006, 0.0], (0.96, 0.95, 0.0)),
    ("soleus", ["soleus", "tibpost", "fdl", "fhl"], [0.0, 0.0, 0.0, 0.0, -0.044, 0.005], [0.0, 0.0, 0.0, 0.0, 0.005, 0.0], (0.97, 0.0, 0.0)),
    ("tibant", ["tibant", "edl", "ehl"], [0.0, 0.0, 0.0, 0.0, 0.042, 0.008], [0.0, 0.0, 0.0, 0.0, -0.006, 0.0], (0.93, 0.0, 0.0)),
    ("peronei", ["perbrev", "perlong"], [0.0, 0.0, 0.0, 0.0, -0.016, -0.032], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0], (0.94, 0.0, 0.0)),
]
MUSCLE_GROUP_NAMES: List[str] = [spec[0] for spec in MUSCLE_GROUP_SPECS]


def default_osim_path() -> str:
    return os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "models",
        "gait23_musculoskeletal.osim",
    )


def default_cop_model_path() -> str:
    return os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "models",
        "cop_mlp_ar.pt",
    )


def _rot_x(a):
    c, s = ca.cos(a), ca.sin(a)
    return ca.vertcat(
        ca.horzcat(1, 0, 0), ca.horzcat(0, c, -s), ca.horzcat(0, s, c)
    )


def _rot_y(a):
    c, s = ca.cos(a), ca.sin(a)
    return ca.vertcat(
        ca.horzcat(c, 0, s), ca.horzcat(0, 1, 0), ca.horzcat(-s, 0, c)
    )


def _rot_z(a):
    c, s = ca.cos(a), ca.sin(a)
    return ca.vertcat(
        ca.horzcat(c, -s, 0), ca.horzcat(s, c, 0), ca.horzcat(0, 0, 1)
    )


def _rot_axis(axis, a):
    u = np.asarray(axis, dtype=float)
    u = u / np.linalg.norm(u)
    ux, uy, uz = u
    c, s = ca.cos(a), ca.sin(a)
    omc = 1.0 - c
    return ca.vertcat(
        ca.horzcat(c + ux * ux * omc, ux * uy * omc - uz * s, ux * uz * omc + uy * s),
        ca.horzcat(uy * ux * omc + uz * s, c + uy * uy * omc, uy * uz * omc - ux * s),
        ca.horzcat(uz * ux * omc - uy * s, uz * uy * omc + ux * s, c + uz * uz * omc),
    )


def _euler_xyz(o):
    return _rot_x(o[0]) @ _rot_y(o[1]) @ _rot_z(o[2])


def _parse_osim_raw(osim_path: str):
    tree = ET.parse(osim_path)
    root = tree.getroot()

    bodies = {}
    for b in root.findall(".//Body"):
        name = b.attrib["name"]
        if "patella" in name:
            continue
        mass = float(b.findtext("mass"))
        com = np.array([float(x) for x in b.findtext("mass_center").split()], dtype=float)
        I6 = [float(x) for x in b.findtext("inertia").split()]
        I = np.array(
            [
                [I6[0], I6[3], I6[4]],
                [I6[3], I6[1], I6[5]],
                [I6[4], I6[5], I6[2]],
            ],
            dtype=float,
        )
        bodies[name] = {"mass": mass, "com": com, "I": I}

    joints = {}
    for j in root.findall(".//JointSet/objects/*"):
        jname = j.attrib["name"]
        frames = j.findall(".//PhysicalOffsetFrame")
        if len(frames) >= 2:
            joints[jname] = (
                np.array([float(x) for x in frames[0].findtext("translation").split()], dtype=float),
                np.array([float(x) for x in frames[0].findtext("orientation").split()], dtype=float),
                np.array([float(x) for x in frames[1].findtext("translation").split()], dtype=float),
                np.array([float(x) for x in frames[1].findtext("orientation").split()], dtype=float),
            )

    markers = {}
    for mk in root.findall(".//Marker"):
        mname = mk.attrib["name"]
        body = mk.findtext("socket_parent_frame").strip().split("/")[-1]
        loc = np.array([float(x) for x in mk.findtext("location").split()], dtype=float)
        markers[mname] = (body, loc)

    muscles = {}
    for m in root.findall(".//ForceSet/objects/*"):
        mname = m.attrib.get("name", "")
        if not (mname.endswith("_r") or mname.endswith("_l")):
            continue
        fmax_txt = m.findtext("max_isometric_force")
        if fmax_txt is None:
            continue
        muscles[mname] = {
            "fmax": float(fmax_txt),
            "lopt": float(m.findtext("optimal_fiber_length")),
            "lts": float(m.findtext("tendon_slack_length")),
            "pen": float(m.findtext("pennation_angle_at_optimal")),
        }

    ref_mass = sum(v["mass"] for v in bodies.values())
    return bodies, joints, markers, muscles, ref_mass


@dataclass
class SubjectScale:
    mass_kg: float = 75.1646
    height_m: float = 1.70
    foot_length_scale: float = 1.0


class MusculoskeletalModel23:
    """23-DOF 3D musculoskeletal model with smooth Hunt-Crossley contacts,
    exact Newton-Euler inverse dynamics, 3D joint reaction loads, and
    18-group lower-limb muscle mechanics."""

    def __init__(
        self,
        subject_mass_kg: float | None = None,
        subject_height_m: float = REF_HEIGHT_M,
        foot_length_scale: float = 1.0,
        osim_path: str | None = None,
        contact_params: Dict[str, float] | None = None,
    ):
        self.osim_path = osim_path or default_osim_path()
        raw_bodies, raw_joints, raw_markers, raw_muscles, self.ref_mass_kg = _parse_osim_raw(
            self.osim_path
        )

        self.mass_kg = float(subject_mass_kg) if subject_mass_kg is not None else float(self.ref_mass_kg)
        self.height_m = float(subject_height_m)
        self.foot_length_scale = float(foot_length_scale)
        self.m_scale = self.mass_kg / self.ref_mass_kg
        self.l_scale = self.height_m / REF_HEIGHT_M
        self.bw_N = self.mass_kg * GRAVITY
        self.condyle_lever_arm_m = 0.040 * self.l_scale

        self.contact_params = dict(CONTACT_DEFAULTS)
        if contact_params:
            self.contact_params.update(contact_params)

        # Scale rigid bodies
        self.bodies = {}
        for name, b in raw_bodies.items():
            foot_xz = self.foot_length_scale if ("calcn" in name or "toes" in name) else 1.0
            svec = np.array([self.l_scale * foot_xz, self.l_scale, self.l_scale * foot_xz])
            self.bodies[name] = {
                "mass": b["mass"] * self.m_scale,
                "com": b["com"] * svec,
                "I": b["I"] * (self.m_scale * (self.l_scale**2)),
            }

        # Scale joint offset translations
        self.xml_joints = {}
        for jname, (p_tr, p_or, c_tr, c_or) in raw_joints.items():
            p_xz = self.foot_length_scale if ("mtp" in jname) else 1.0
            p_svec = np.array([self.l_scale * p_xz, self.l_scale, self.l_scale * p_xz])
            c_svec = np.array([self.l_scale, self.l_scale, self.l_scale])
            self.xml_joints[jname] = (p_tr * p_svec, p_or.copy(), c_tr * c_svec, c_or.copy())

        # Scale anatomical markers
        self.markers = {}
        for mname, expected_body in MARKER_SPECS:
            if mname in raw_markers:
                body, loc = raw_markers[mname]
            else:
                body, loc = expected_body, np.zeros(3)
            foot_xz = self.foot_length_scale if ("calcn" in body or "toes" in body) else 1.0
            svec = np.array([self.l_scale * foot_xz, self.l_scale, self.l_scale * foot_xz])
            self.markers[mname] = (body, loc * svec)

        # Scale contact spheres (X/Z scaled with foot length & height, Y & radius kept physiological)
        self.spheres = []
        for sname, bname, rad, loc in REFERENCE_CONTACT_SPHERES:
            s_loc = np.array(
                [
                    loc[0] * self.l_scale * self.foot_length_scale,
                    loc[1],
                    loc[2] * self.l_scale * self.foot_length_scale,
                ],
                dtype=float,
            )
            self.spheres.append((sname, bname, float(rad), s_loc))

        # Build scaled 18-group muscle parameters per leg
        self.muscle_groups = {"r": [], "l": []}
        force_scale = self.m_scale ** (2.0 / 3.0)
        for side in ("r", "l"):
            for gname, prefixes, r_base, r_slope, comp_cos in MUSCLE_GROUP_SPECS:
                fmax_sum = 0.0
                lopt_num = 0.0
                lts_num = 0.0
                pen_num = 0.0
                for pref in prefixes:
                    key = f"{pref}_{side}"
                    if key in raw_muscles:
                        m = raw_muscles[key]
                        fmax_sum += m["fmax"]
                        lopt_num += m["fmax"] * m["lopt"]
                        lts_num += m["fmax"] * m["lts"]
                        pen_num += m["fmax"] * m["pen"]
                if fmax_sum <= 0:
                    fmax_sum = 500.0
                    lopt = 0.08
                    lts = 0.15
                    pen = 0.15
                else:
                    lopt = lopt_num / fmax_sum
                    lts = lts_num / fmax_sum
                    pen = pen_num / fmax_sum
                self.muscle_groups[side].append(
                    {
                        "name": f"{gname}_{side}",
                        "group": gname,
                        "fmax": float(fmax_sum * force_scale),
                        "lopt": float(lopt * self.l_scale),
                        "lts": float(lts * self.l_scale),
                        "pen": float(pen),
                        "r_base": np.asarray(r_base, dtype=float) * self.l_scale,
                        "r_slope": np.asarray(r_slope, dtype=float) * self.l_scale,
                        "comp_cos": tuple(float(c) for c in comp_cos),
                    }
                )

        self._build_casadi_functions()

    def _build_casadi_functions(self):
        nq = len(JOINTS_23)
        idx = JOINT_INDEX
        q = ca.SX.sym("q", nq)
        qd = ca.SX.sym("qd", nq)
        qdd = ca.SX.sym("qdd", nq)
        v_belt_xz = ca.SX.sym("v_belt_xz", 2)  # ground belt velocity in world XZ (moves foot backward relative to ground when >0 along heading)
        k_scale = ca.SX.sym("k_scale", 1)
        y_floor = ca.SX.sym("y_floor", 1)

        state = {}
        p_pel = ca.vertcat(q[idx["pelvis_tx"]], q[idx["pelvis_ty"]], q[idx["pelvis_tz"]])
        v_pel = ca.vertcat(qd[idx["pelvis_tx"]], qd[idx["pelvis_ty"]], qd[idx["pelvis_tz"]])
        a_pel = ca.vertcat(qdd[idx["pelvis_tx"]], qdd[idx["pelvis_ty"]], qdd[idx["pelvis_tz"]])
        R_cur = ca.DM.eye(3)
        w_pel = ca.SX.zeros(3)
        al_pel = ca.SX.zeros(3)
        for qn, ax in (
            ("pelvis_tilt", [0, 0, 1]),
            ("pelvis_list", [1, 0, 0]),
            ("pelvis_rotation", [0, 1, 0]),
        ):
            qi, qdi, qddi = q[idx[qn]], qd[idx[qn]], qdd[idx[qn]]
            u_W = R_cur @ ca.DM(ax)
            al_pel = al_pel + ca.cross(w_pel, u_W * qdi) + u_W * qddi
            w_pel = w_pel + u_W * qdi
            R_cur = R_cur @ _rot_axis(ax, qi)
        state["pelvis"] = (p_pel, R_cur, v_pel, w_pel, a_pel, al_pel)

        def add_body(parent_name, body_name, jname, q_names, axes_local):
            p_p, R_p, v_p, w_p, a_p, al_p = state[parent_name]
            p_tr, p_or, c_tr, c_or = self.xml_joints[jname]
            Rp0, Rc0 = _euler_xyz(p_or), _euler_xyz(c_or)
            r_pj = R_p @ ca.DM(p_tr)
            p_j = p_p + r_pj
            v_j = v_p + ca.cross(w_p, r_pj)
            a_j = a_p + ca.cross(al_p, r_pj) + ca.cross(w_p, ca.cross(w_p, r_pj))
            R_cur_l, w_cur, al_cur = R_p @ Rp0, w_p, al_p
            for qn, ax in zip(q_names, axes_local):
                qi, qdi, qddi = q[idx[qn]], qd[idx[qn]], qdd[idx[qn]]
                u_W = R_cur_l @ ca.DM(ax)
                al_cur = al_cur + ca.cross(w_cur, u_W * qdi) + u_W * qddi
                w_cur = w_cur + u_W * qdi
                R_cur_l = R_cur_l @ _rot_axis(ax, qi)
            R_c = R_cur_l @ Rc0.T
            r_jc = -R_c @ ca.DM(c_tr)
            state[body_name] = (
                p_j + r_jc,
                R_c,
                v_j + ca.cross(w_cur, r_jc),
                w_cur,
                a_j + ca.cross(al_cur, r_jc) + ca.cross(w_cur, ca.cross(w_cur, r_jc)),
                al_cur,
            )

        add_body(
            "pelvis",
            "torso",
            "back",
            ["lumbar_extension", "lumbar_bending", "lumbar_rotation"],
            [[0, 0, 1], [1, 0, 0], [0, 1, 0]],
        )
        # Exact OSIM coordinate sign conventions: hip_l has -1 on adduction & rotation
        hip_axes = {
            "r": [[0, 0, 1], [1, 0, 0], [0, 1, 0]],
            "l": [[0, 0, 1], [-1, 0, 0], [0, -1, 0]],
        }
        knee_axes = {"r": [[1, 0, 0]], "l": [[-1, 0, 0]]}
        for s in ("r", "l"):
            add_body(
                "pelvis",
                f"femur_{s}",
                f"hip_{s}",
                [f"hip_flexion_{s}", f"hip_adduction_{s}", f"hip_rotation_{s}"],
                hip_axes[s],
            )
            add_body(f"femur_{s}", f"tibia_{s}", f"walker_knee_{s}", [f"knee_angle_{s}"], knee_axes[s])
            add_body(f"tibia_{s}", f"talus_{s}", f"ankle_{s}", [f"ankle_angle_{s}"], [[0, 0, 1]])
            add_body(f"talus_{s}", f"calcn_{s}", f"subtalar_{s}", [f"subtalar_angle_{s}"], [[0, 0, 1]])
            add_body(f"calcn_{s}", f"toes_{s}", f"mtp_{s}", [f"mtp_angle_{s}"], [[0, 0, 1]])

        # Smooth Hunt-Crossley 12-sphere foot-ground contact model
        stiff0 = self.contact_params["stiffness"]
        diss = self.contact_params["dissipation"]
        mu_s = self.contact_params["mu_s"]
        mu_d = self.contact_params["mu_d"]
        mu_v = self.contact_params["mu_v"]
        v_t = self.contact_params["v_t"]
        bd, bv, cf = 300.0, 50.0, 1e-5

        def smooth_hc(p_s, v_s, radius):
            depth = radius - (p_s[1] - y_floor)
            v_n = -v_s[1]
            k_eff = 0.5 * ((stiff0 * k_scale) ** (2.0 / 3.0))
            d_smooth = ca.sqrt(depth**2 + 1e-6)
            f_h = (4.0 / 3.0) * k_eff * ca.sqrt(radius * k_eff) * (d_smooth * ca.sqrt(d_smooth))
            s_d = 0.5 + 0.5 * ca.tanh(bd * depth)
            damp = 1.0 + 1.5 * diss * v_n
            s_v = 0.5 + 0.5 * ca.tanh(bv * (v_n + 2.0 / (3.0 * diss)))
            fn = (f_h * damp * s_v + cf * depth) * s_d
            # Belt velocity: treadmill belt moves backward relative to forward heading -> add v_belt_xz to relative slip
            vt_x = v_s[0] + v_belt_xz[0]
            vt_z = v_s[2] + v_belt_xz[1]
            vt_norm = ca.sqrt(vt_x**2 + vt_z**2 + 1e-6)
            v_rel = vt_norm / v_t
            mu = (
                mu_d * ca.tanh(4.0 * v_rel)
                + (mu_s - mu_d) * (v_rel / (0.25 * v_rel**2 + 0.75) ** 2)
                + mu_v * vt_norm
            )
            fx = -fn * mu * (vt_x / vt_norm)
            fz = -fn * mu * (vt_z / vt_norm)
            f_W = ca.vertcat(fx, fn, fz)
            p_app = ca.vertcat(p_s[0], y_floor, p_s[2])
            return f_W, ca.cross(p_app, f_W), p_app

        ext_W = {b: (ca.SX.zeros(3), ca.SX.zeros(3)) for b in state}
        grf_r, grf_l = ca.SX.zeros(3), ca.SX.zeros(3)
        grm_r, grm_l = ca.SX.zeros(3), ca.SX.zeros(3)
        sphere_grf_list = []
        sphere_pos_list = []
        for sname, bname, rad, loc in self.spheres:
            p_b, R_b, v_b, w_b, a_b, al_b = state[bname]
            r_W = R_b @ ca.DM(loc)
            p_s = p_b + r_W
            v_s = v_b + ca.cross(w_b, r_W)
            f_W, m_W, p_app = smooth_hc(p_s, v_s, rad)
            sphere_grf_list.append(f_W)
            sphere_pos_list.append(p_s)
            if sname.endswith("_r"):
                grf_r = grf_r + f_W
                grm_r = grm_r + m_W
            else:
                grf_l = grf_l + f_W
                grm_l = grm_l + m_W
            f_old, m_old = ext_W[bname]
            ext_W[bname] = (f_old + f_W, m_old + ca.cross(p_app - p_b, f_W))

        # Exact backward Newton-Euler wrench recursion
        g_vec = ca.DM([0.0, -GRAVITY, 0.0])
        children = {
            "pelvis": ["torso", "femur_r", "femur_l"],
            "torso": [],
            "femur_r": ["tibia_r"],
            "tibia_r": ["talus_r"],
            "talus_r": ["calcn_r"],
            "calcn_r": ["toes_r"],
            "toes_r": [],
            "femur_l": ["tibia_l"],
            "tibia_l": ["talus_l"],
            "talus_l": ["calcn_l"],
            "calcn_l": ["toes_l"],
            "toes_l": [],
        }
        order_post = [
            "toes_r", "calcn_r", "talus_r", "tibia_r", "femur_r",
            "toes_l", "calcn_l", "talus_l", "tibia_l", "femur_l",
            "torso", "pelvis",
        ]

        wrench_at_origin = {}
        com_pos = ca.SX.zeros(3)
        com_vel = ca.SX.zeros(3)
        com_acc = ca.SX.zeros(3)
        total_m = 0.0
        for bname in order_post:
            p_b, R_b, v_b, w_b, a_b, al_b = state[bname]
            m = self.bodies[bname]["mass"]
            total_m += m
            c_W = R_b @ ca.DM(self.bodies[bname]["com"])
            p_c = p_b + c_W
            v_c = v_b + ca.cross(w_b, c_W)
            a_c = a_b + ca.cross(al_b, c_W) + ca.cross(w_b, ca.cross(w_b, c_W))
            com_pos = com_pos + m * p_c
            com_vel = com_vel + m * v_c
            com_acc = com_acc + m * a_c
            F_in = m * (a_c - g_vec)
            I_W = R_b @ ca.DM(self.bodies[bname]["I"]) @ R_b.T
            M_in_o = I_W @ al_b + ca.cross(w_b, I_W @ w_b) + ca.cross(c_W, F_in)
            f_ext, m_ext = ext_W[bname]
            F_net = F_in - f_ext
            M_net = M_in_o - m_ext
            for ch in children[bname]:
                p_ch = state[ch][0]
                F_ch, M_ch = wrench_at_origin[ch]
                F_net = F_net + F_ch
                M_net = M_net + M_ch + ca.cross(p_ch - p_b, F_ch)
            wrench_at_origin[bname] = (F_net, M_net)

        com_pos = com_pos / total_m
        com_vel = com_vel / total_m
        com_acc = com_acc / total_m

        # Generalized torques tau (23,)
        tau = ca.SX.zeros(nq)
        F_pel, M_pel = wrench_at_origin["pelvis"]
        tau[idx["pelvis_tx"]] = F_pel[0]
        tau[idx["pelvis_ty"]] = F_pel[1]
        tau[idx["pelvis_tz"]] = F_pel[2]
        R_cur_p = ca.DM.eye(3)
        for qn, ax in (
            ("pelvis_tilt", [0, 0, 1]),
            ("pelvis_list", [1, 0, 0]),
            ("pelvis_rotation", [0, 1, 0]),
        ):
            tau[idx[qn]] = ca.dot(R_cur_p @ ca.DM(ax), M_pel)
            R_cur_p = R_cur_p @ _rot_axis(ax, q[idx[qn]])

        def project_joint(parent_name, child_name, jname, q_names, axes_local):
            p_p, R_p = state[parent_name][0], state[parent_name][1]
            p_c = state[child_name][0]
            p_tr, p_or, _, _ = self.xml_joints[jname]
            p_j = p_p + R_p @ ca.DM(p_tr)
            F_ch, M_ch = wrench_at_origin[child_name]
            M_j = M_ch + ca.cross(p_c - p_j, F_ch)
            R_cur_j = R_p @ _euler_xyz(p_or)
            for qn, ax in zip(q_names, axes_local):
                tau[idx[qn]] = ca.dot(R_cur_j @ ca.DM(ax), M_j)
                R_cur_j = R_cur_j @ _rot_axis(ax, q[idx[qn]])
            return p_j, F_ch, M_j

        project_joint(
            "pelvis",
            "torso",
            "back",
            ["lumbar_extension", "lumbar_bending", "lumbar_rotation"],
            [[0, 0, 1], [1, 0, 0], [0, 1, 0]],
        )
        joint_rxn = {}
        for s in ("r", "l"):
            _, F_hip, M_hip = project_joint(
                "pelvis",
                f"femur_{s}",
                f"hip_{s}",
                [f"hip_flexion_{s}", f"hip_adduction_{s}", f"hip_rotation_{s}"],
                hip_axes[s],
            )
            _, F_knee, M_knee = project_joint(
                f"femur_{s}", f"tibia_{s}", f"walker_knee_{s}", [f"knee_angle_{s}"], knee_axes[s]
            )
            _, F_ank, M_ank = project_joint(
                f"tibia_{s}", f"talus_{s}", f"ankle_{s}", [f"ankle_angle_{s}"], [[0, 0, 1]]
            )
            project_joint(
                f"talus_{s}", f"calcn_{s}", f"subtalar_{s}", [f"subtalar_angle_{s}"], [[0, 0, 1]]
            )
            project_joint(
                f"calcn_{s}", f"toes_{s}", f"mtp_{s}", [f"mtp_angle_{s}"], [[0, 0, 1]]
            )
            # Express intersegmental joint reaction forces & moments in child body frame
            R_fem = state[f"femur_{s}"][1]
            R_tib = state[f"tibia_{s}"][1]
            R_tal = state[f"talus_{s}"][1]
            F_hip_loc = R_fem.T @ F_hip
            F_knee_loc = R_tib.T @ F_knee
            M_knee_loc = R_tib.T @ M_knee
            F_ank_loc = R_tal.T @ F_ank
            # Compressive intersegmental forces (positive = axial compression on distal segment)
            kam_s = -M_knee_loc[0] if s == "r" else M_knee_loc[0]
            joint_rxn[s] = ca.vertcat(-F_ank_loc[1], -F_knee_loc[1], -F_hip_loc[1], kam_s)

        # Anatomical markers forward kinematics
        marker_names = [m[0] for m in MARKER_SPECS]
        marker_pos_list = []
        for mname in marker_names:
            bname, loc = self.markers[mname]
            p_b, R_b = state[bname][0], state[bname][1]
            marker_pos_list.append(p_b + R_b @ ca.DM(loc))
        markers_flat = ca.vertcat(*marker_pos_list)  # (3 * n_markers,)

        foot_origins = ca.vertcat(
            state["calcn_r"][0], state["toes_r"][0], state["calcn_l"][0], state["toes_l"][0]
        )

        # Primary CasADi function for optimal control & verification
        self.f_dynamics = ca.Function(
            "f_dynamics",
            [q, qd, qdd, v_belt_xz, k_scale, y_floor],
            [tau, grf_r, grf_l, grm_r, grm_l, joint_rxn["r"], joint_rxn["l"], foot_origins],
            ["q", "qd", "qdd", "v_belt_xz", "k_scale", "y_floor"],
            ["tau", "grf_r", "grf_l", "grm_r", "grm_l", "rxn_r", "rxn_l", "foot_origins"],
        )

        # Inverse dynamics with EXTERNAL prescribed (grf_r, grm_r, grf_l, grm_l) instead of contact spheres
        # (used for evaluating pure-ML inverse dynamics baselines!)
        grf_r_ext = ca.SX.sym("grf_r_ext", 3)
        grm_r_ext = ca.SX.sym("grm_r_ext", 3)
        grf_l_ext = ca.SX.sym("grf_l_ext", 3)
        grm_l_ext = ca.SX.sym("grm_l_ext", 3)
        ext_W_prescribed = {b: (ca.SX.zeros(3), ca.SX.zeros(3)) for b in state}
        # Apply external wrench to calcn_r and calcn_l (moment about body origin = grm_origin - p_b x grf)
        p_cr = state["calcn_r"][0]
        p_cl = state["calcn_l"][0]
        ext_W_prescribed["calcn_r"] = (grf_r_ext, grm_r_ext - ca.cross(p_cr, grf_r_ext))
        ext_W_prescribed["calcn_l"] = (grf_l_ext, grm_l_ext - ca.cross(p_cl, grf_l_ext))

        wrench_ext = {}
        for bname in order_post:
            p_b, R_b, v_b, w_b, a_b, al_b = state[bname]
            m = self.bodies[bname]["mass"]
            c_W = R_b @ ca.DM(self.bodies[bname]["com"])
            a_c = a_b + ca.cross(al_b, c_W) + ca.cross(w_b, ca.cross(w_b, c_W))
            F_in = m * (a_c - g_vec)
            I_W = R_b @ ca.DM(self.bodies[bname]["I"]) @ R_b.T
            M_in_o = I_W @ al_b + ca.cross(w_b, I_W @ w_b) + ca.cross(c_W, F_in)
            fe, me = ext_W_prescribed[bname]
            F_net = F_in - fe
            M_net = M_in_o - me
            for ch in children[bname]:
                p_ch = state[ch][0]
                F_ch, M_ch = wrench_ext[ch]
                F_net = F_net + F_ch
                M_net = M_net + M_ch + ca.cross(p_ch - p_b, F_ch)
            wrench_ext[bname] = (F_net, M_net)

        tau_ext = ca.SX.zeros(nq)
        Fp_e, Mp_e = wrench_ext["pelvis"]
        tau_ext[idx["pelvis_tx"]] = Fp_e[0]
        tau_ext[idx["pelvis_ty"]] = Fp_e[1]
        tau_ext[idx["pelvis_tz"]] = Fp_e[2]
        R_cp = ca.DM.eye(3)
        for qn, ax in (("pelvis_tilt", [0, 0, 1]), ("pelvis_list", [1, 0, 0]), ("pelvis_rotation", [0, 1, 0])):
            tau_ext[idx[qn]] = ca.dot(R_cp @ ca.DM(ax), Mp_e)
            R_cp = R_cp @ _rot_axis(ax, q[idx[qn]])

        def proj_ext(parent_name, child_name, jname, q_names, axes_local):
            p_p, R_p = state[parent_name][0], state[parent_name][1]
            p_c = state[child_name][0]
            p_tr, p_or, _, _ = self.xml_joints[jname]
            p_j = p_p + R_p @ ca.DM(p_tr)
            F_ch, M_ch = wrench_ext[child_name]
            M_j = M_ch + ca.cross(p_c - p_j, F_ch)
            R_cj = R_p @ _euler_xyz(p_or)
            for qn, ax in zip(q_names, axes_local):
                tau_ext[idx[qn]] = ca.dot(R_cj @ ca.DM(ax), M_j)
                R_cj = R_cj @ _rot_axis(ax, q[idx[qn]])
            return F_ch, M_j

        proj_ext("pelvis", "torso", "back", ["lumbar_extension", "lumbar_bending", "lumbar_rotation"], [[0, 0, 1], [1, 0, 0], [0, 1, 0]])
        rxn_ext = {}
        for s in ("r", "l"):
            F_h, _ = proj_ext("pelvis", f"femur_{s}", f"hip_{s}", [f"hip_flexion_{s}", f"hip_adduction_{s}", f"hip_rotation_{s}"], hip_axes[s])
            F_k, M_k = proj_ext(f"femur_{s}", f"tibia_{s}", f"walker_knee_{s}", [f"knee_angle_{s}"], knee_axes[s])
            F_a, _ = proj_ext(f"tibia_{s}", f"talus_{s}", f"ankle_{s}", [f"ankle_angle_{s}"], [[0, 0, 1]])
            proj_ext(f"talus_{s}", f"calcn_{s}", f"subtalar_{s}", [f"subtalar_angle_{s}"], [[0, 0, 1]])
            proj_ext(f"calcn_{s}", f"toes_{s}", f"mtp_{s}", [f"mtp_angle_{s}"], [[0, 0, 1]])
            F_h_l = state[f"femur_{s}"][1].T @ F_h
            F_k_l = state[f"tibia_{s}"][1].T @ F_k
            M_k_l = state[f"tibia_{s}"][1].T @ M_k
            F_a_l = state[f"talus_{s}"][1].T @ F_a
            kam_s = -M_k_l[0] if s == "r" else M_k_l[0]
            rxn_ext[s] = ca.vertcat(-F_a_l[1], -F_k_l[1], -F_h_l[1], kam_s)

        self.f_inverse_dynamics_ext = ca.Function(
            "f_inverse_dynamics_ext",
            [q, qd, qdd, grf_r_ext, grm_r_ext, grf_l_ext, grm_l_ext],
            [tau_ext, rxn_ext["r"], rxn_ext["l"]],
        )

        self.f_markers = ca.Function("f_markers", [q], [markers_flat])
        self.f_com = ca.Function("f_com", [q, qd, qdd], [com_pos, com_vel, com_acc])
        self.f_spheres = ca.Function(
            "f_spheres",
            [q, qd, v_belt_xz, k_scale, y_floor],
            [ca.horzcat(*sphere_pos_list), ca.horzcat(*sphere_grf_list)],
        )
        self.marker_names = marker_names

    def eval_dynamics_numpy(
        self,
        q: np.ndarray,
        qd: np.ndarray,
        qdd: np.ndarray,
        v_belt_xz: np.ndarray | Tuple[float, float] = (0.0, 0.0),
        k_scale: float = 1.0,
        y_floor: float = 0.0,
    ) -> Dict[str, np.ndarray]:
        """Evaluate exact 23-DOF RNEA + 12-sphere Hunt-Crossley dynamics over T frames.

        Parameters
        ----------
        q, qd, qdd : (23, T) arrays
        v_belt_xz : (2,) ground treadmill belt velocity [vx, vz] in world frame
        """
        q = np.asarray(q, dtype=float)
        qd = np.asarray(qd, dtype=float)
        qdd = np.asarray(qdd, dtype=float)
        T = q.shape[1]
        vb = np.asarray(v_belt_xz, dtype=float).reshape(2, 1) * np.ones((1, T))
        ks = np.full((1, T), float(k_scale))
        yf = np.full((1, T), float(y_floor))

        f_map = self.f_dynamics.map(T)
        tau, grf_r, grf_l, grm_r, grm_l, rxn_r, rxn_l, foot_orig = f_map(
            q, qd, qdd, vb, ks, yf
        )
        tau = np.asarray(tau, dtype=float)
        grf_r = np.asarray(grf_r, dtype=float)
        grf_l = np.asarray(grf_l, dtype=float)
        grm_r = np.asarray(grm_r, dtype=float)
        grm_l = np.asarray(grm_l, dtype=float)
        rxn_r = np.asarray(rxn_r, dtype=float)
        rxn_l = np.asarray(rxn_l, dtype=float)
        foot_orig = np.asarray(foot_orig, dtype=float)

        cop_r = compute_cop_from_wrench(grf_r, grm_r, threshold_N=10.0)
        cop_l = compute_cop_from_wrench(grf_l, grm_l, threshold_N=10.0)

        return {
            "tau": tau,
            "pelvis_residual_moment": tau[0:3, :],
            "pelvis_residual_force": tau[3:6, :],
            "grf_r": grf_r,
            "grf_l": grf_l,
            "grm_r": grm_r,
            "grm_l": grm_l,
            "cop_r": cop_r,
            "cop_l": cop_l,
            "rxn_r": rxn_r,  # (4, T): [ankle_comp, knee_comp, hip_comp, KAM]
            "rxn_l": rxn_l,
            "foot_origins": foot_orig,  # (12, T): calcn_r, toes_r, calcn_l, toes_l
        }

    def eval_inverse_dynamics_external(
        self,
        q: np.ndarray,
        qd: np.ndarray,
        qdd: np.ndarray,
        grf_r: np.ndarray,
        cop_r: np.ndarray,
        grf_l: np.ndarray,
        cop_l: np.ndarray,
        free_moment_r: np.ndarray | None = None,
        free_moment_l: np.ndarray | None = None,
    ) -> Dict[str, np.ndarray]:
        """Exact inverse dynamics given prescribed external GRF and COP (ML-only baseline)."""
        T = q.shape[1]
        grm_r = np.cross(cop_r.T, grf_r.T).T
        grm_l = np.cross(cop_l.T, grf_l.T).T
        if free_moment_r is not None:
            grm_r = grm_r + free_moment_r
        if free_moment_l is not None:
            grm_l = grm_l + free_moment_l
        f_map = self.f_inverse_dynamics_ext.map(T)
        tau, rxn_r, rxn_l = f_map(q, qd, qdd, grf_r, grm_r, grf_l, grm_l)
        tau = np.asarray(tau, dtype=float)
        return {
            "tau": tau,
            "pelvis_residual_moment": tau[0:3, :],
            "pelvis_residual_force": tau[3:6, :],
            "rxn_r": np.asarray(rxn_r, dtype=float),
            "rxn_l": np.asarray(rxn_l, dtype=float),
        }

    def eval_markers_numpy(self, q: np.ndarray) -> Dict[str, np.ndarray]:
        """Compute 3D world positions of all anatomical markers: dict[name] -> (T, 3)."""
        q = np.asarray(q, dtype=float)
        T = q.shape[1]
        flat = np.asarray(self.f_markers.map(T)(q), dtype=float)  # (3*M, T)
        out = {}
        for i, mname in enumerate(self.marker_names):
            out[mname] = flat[3 * i : 3 * i + 3, :].T
        return out

    def compute_com_kinematics(
        self, q: np.ndarray, qd: np.ndarray, qdd: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute whole-body CoM position, velocity, acceleration: each (3, T)."""
        T = q.shape[1]
        p, v, a = self.f_com.map(T)(q, qd, qdd)
        return np.asarray(p, dtype=float), np.asarray(v, dtype=float), np.asarray(a, dtype=float)

    def extract_10dof_moments(
        self, tau: np.ndarray, rxn_leg: np.ndarray, leg: str
    ) -> np.ndarray:
        """Extract the ordered 10 clinical lower-limb & lumbar moments (10, T) in Nm."""
        s = leg.lower()
        assert s in ("l", "r")
        idx = JOINT_INDEX
        out = np.vstack(
            [
                tau[idx[f"ankle_angle_{s}"], :],
                tau[idx[f"subtalar_angle_{s}"], :],
                tau[idx[f"knee_angle_{s}"], :],
                rxn_leg[3, :],  # Knee adduction moment (KAM)
                tau[idx[f"hip_adduction_{s}"], :],
                tau[idx[f"hip_flexion_{s}"], :],
                tau[idx[f"hip_rotation_{s}"], :],
                tau[idx["lumbar_bending"], :],
                tau[idx["lumbar_extension"], :],
                tau[idx["lumbar_rotation"], :],
            ]
        )
        return out

    def get_lower_limb_muscle_geometry(
        self, q_col: np.ndarray, qd_col: np.ndarray, leg: str
    ) -> Dict[str, np.ndarray]:
        """Compute moment-arm matrix R (6, 18), active force capacity F_act_max (18,),
        passive fiber force F_pas (18,), and joint compressive cosines (3, 18) for a frame.

        Uses DeGrooteFregly2016MuscleModel active force-length, active force-velocity,
        and passive fiber force curves directly with the scaled OSIM muscle parameters.
        """
        s = leg.lower()
        idx = JOINT_INDEX
        q6 = np.array(
            [
                q_col[idx[f"hip_flexion_{s}"]],
                q_col[idx[f"hip_adduction_{s}"]],
                q_col[idx[f"hip_rotation_{s}"]],
                q_col[idx[f"knee_angle_{s}"]],
                q_col[idx[f"ankle_angle_{s}"]],
                q_col[idx[f"subtalar_angle_{s}"]],
            ],
            dtype=float,
        )
        qd6 = np.array(
            [
                qd_col[idx[f"hip_flexion_{s}"]],
                qd_col[idx[f"hip_adduction_{s}"]],
                qd_col[idx[f"hip_rotation_{s}"]],
                qd_col[idx[f"knee_angle_{s}"]],
                qd_col[idx[f"ankle_angle_{s}"]],
                qd_col[idx[f"subtalar_angle_{s}"]],
            ],
            dtype=float,
        )

        groups = self.muscle_groups[s]
        n_m = len(groups)
        R = np.zeros((6, n_m), dtype=float)
        f_act_cap = np.zeros(n_m, dtype=float)
        f_pas = np.zeros(n_m, dtype=float)
        comp_cos = np.zeros((3, n_m), dtype=float)  # [ankle, knee, hip]

        for m_i, g in enumerate(groups):
            r_vec = g["r_base"] + g["r_slope"] * q6
            R[:, m_i] = r_vec
            # Muscle-tendon length change relative to neutral anatomical pose (dl_mt = -sum(r_j * q_j))
            dl_mt = -float(np.dot(g["r_base"], q6) + 0.5 * np.dot(g["r_slope"], q6**2))
            v_mt = -float(np.dot(r_vec, qd6))
            lopt = g["lopt"]
            pen = g["pen"]
            cos_p = np.cos(pen)
            # Compliant-tendon effective series length and operating fiber length/velocity
            l_eff = lopt * cos_p + 0.25 * g["lts"]
            l_tilde = float(np.clip(0.95 + dl_mt / max(l_eff, 1e-4), 0.55, 1.35))
            v_max = 10.0 * lopt
            v_tilde = float(np.clip(v_mt * cos_p / max(v_max, 1e-4), -0.95, 0.95))

            mt_params = np.array([g["fmax"], lopt, g["lts"], pen, v_max], dtype=float)
            mm = DeGrooteFregly2016MuscleModel(
                mt_params, 1.0, lopt + g["lts"], 0.0, 0.0, 0.0, 35.0, 0.0, 0.5
            )
            fl = float(mm.evalActiveFiberLengthForce(l_tilde))
            fv = float(mm.evalActiveFiberVelocityForce(v_tilde))
            fp = float(mm.evalPassiveFiberForce(l_tilde))

            f_act_cap[m_i] = max(g["fmax"] * fl * fv * cos_p, 1.0)
            f_pas[m_i] = max(g["fmax"] * fp * cos_p, 0.0)
            comp_cos[:, m_i] = g["comp_cos"]

        return {
            "moment_arms": R,
            "f_act_cap": f_act_cap,
            "f_pas": f_pas,
            "comp_cos": comp_cos,
        }

    def compute_joint_contact_and_mcf(
        self,
        q: np.ndarray,
        qd: np.ndarray,
        rxn_leg: np.ndarray,
        activations: np.ndarray,
        leg: str,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute total compressive JCF (3, T) [ankle, knee, hip] and medial knee
        contact force MCF (T,) in Newtons from intersegmental reactions + muscle activations."""
        T = q.shape[1]
        jcf = np.zeros((3, T), dtype=float)
        mcf = np.zeros(T, dtype=float)
        for k in range(T):
            geom = self.get_lower_limb_muscle_geometry(q[:, k], qd[:, k], leg)
            f_m = activations[:, k] * geom["f_act_cap"] + geom["f_pas"]
            f_musc_comp = geom["comp_cos"] @ f_m  # (3,): [ankle, knee, hip]
            jcf[:, k] = np.maximum(0.0, rxn_leg[0:3, k] + f_musc_comp)
            kam_k = float(rxn_leg[3, k])
            mcf[k] = float(
                np.clip(
                    0.5 * jcf[1, k] + kam_k / self.condyle_lever_arm_m,
                    0.0,
                    jcf[1, k],
                )
            )
        return jcf, mcf


def compute_cop_from_wrench(
    grf: np.ndarray, grm: np.ndarray, threshold_N: float = 10.0
) -> np.ndarray:
    """Compute world-frame COP [px, 0, pz] from resultant GRF & GRM about origin."""
    T = grf.shape[1]
    cop = np.zeros((3, T), dtype=float)
    mask = grf[1, :] > threshold_N
    if np.any(mask):
        cop[0, mask] = grm[2, mask] / grf[1, mask]
        cop[2, mask] = -grm[0, mask] / grf[1, mask]
    return cop
