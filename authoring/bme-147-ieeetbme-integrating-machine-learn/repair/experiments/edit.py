from pathlib import Path
s=Path("before.sh").read_text()
def sub(a,b,new):
 global s
 i=s.index(a)
 s=s[:i]+new+s[s.index(b,i):]
sub('def _get_first_marker','def estimate_heading', '''def canonical_markers(markers):
    """Resolve each anatomical landmark independently, including mixed TRC exports."""
    result = {}
    for suffix in ("_study_offsetRemoved", "_study", ""):
        for name, xyz in markers.items():
            if name.endswith(suffix):
                base = name.removesuffix(suffix)
                if not base.endswith(("_study", "_study_offsetRemoved")):
                    result.setdefault(base, xyz)
    return result


''')
for start in ('    r_psis = _get_first_marker','    r_calc = _get_first_marker'):
 sub(start,'\n\n',('''    markers = canonical_markers(markers)
    r_calc, r_toe = markers["r_calc"], markers["r_toe"]
    l_calc, l_toe = markers["L_calc"], markers["L_toe"]
''' if 'calc' in start else '''    markers = canonical_markers(markers)
''')+'''    r_psis, l_psis = markers["r.PSIS"], markers["L.PSIS"]
    r_asis, l_asis = markers["r.ASIS"], markers["L.ASIS"]''')
s=s.replace('    gait_events = segment_walking_events(','''    marker_dict["markers"] = canonical_markers(marker_dict["markers"])
    marker_dict["marker_names"] = list(marker_dict["markers"])
    gait_events = segment_walking_events(''')
s=s.replace('import estimate_heading_angle_deg','import canonical_markers, estimate_heading_angle_deg').replace('mks = md["markers"]','mks = canonical_markers(md["markers"])').replace('mks = refined_kinematics["markers"]','mks = canonical_markers(refined_kinematics["markers"])')
s=s.replace('    treadmill_speed_mps: float = 0.0,','    treadmill_speed_mps: float = 0.0,\n    belt_xz=None,')
s=s.replace('    # Rotate world markers','''    if belt_xz is not None and np.linalg.norm(belt_xz) > 0:
        heading_deg = np.degrees(np.arctan2(-belt_xz[1], belt_xz[0]))
        treadmill_speed_mps = np.linalg.norm(belt_xz)

    # Rotate world markers''')
s=s.replace('        Fy_clean = np.where(airborne, 0.0, Fy)','''        # Kinematics can lag impact. Only suppress low airborne forces.
        Fy_clean = np.where(airborne & (Fy < 90.0), 0.0, Fy)''')
s=s.replace('        "mask_r": maskR,','        "fy_r": Fy_R_clean,\n        "fy_l": Fy_L_clean,\n        "mask_r": maskR,')
sub('    # 1. Foot-clearance','    # 2. Hampel','''    # Reuse the same gated samples as the autoregressor on the GRF clock.
    if cop_prediction is not None:
        for side in ("l", "r"):
            grf_raw[side][:, cop_prediction[f"fy_{side}"] <= 0] = 0.0

''')
s=s.replace('    refined_kinematics: Optional[Dict],','    cop_prediction: Optional[Dict],').replace('qdd_ref, t_grid, refined_kinematics)','qdd_ref, t_grid, cop_prediction)')
sub('    # Exact lab treadmill','    fwd_dir_xz =','''    v_belt_xz = np.asarray(trial_meta.get("treadmill_belt_velocity_xz", [0., 0.]), dtype=float)
    v_belt = np.linalg.norm(v_belt_xz)
    psi = np.deg2rad(heading_deg)
''')
s=s.replace('        treadmill_speed_mps=float(trial_meta.get("treadmill_speed_mps", 0.0)),','        belt_xz=trial_meta.get("treadmill_belt_velocity_xz"),')
s=s.replace('            cop_target[side] = np.vstack([np.interp(t_grid, t_cop, cw[c]) for c in range(3)])','''            # Interpolate loaded coordinates only. The swing sentinel is not a lab position.
            loaded = cop_prediction[f"mask_{side}"]
            cop_target[side] = np.vstack([np.interp(t_grid, t_cop[loaded], row[loaded]) for row in cw])''')
s=s.replace('cutoff_frequency=5.0','cutoff_frequency=6.0').replace('cutoff_frequency=8.0','cutoff_frequency=12.0')
s=s.replace('    qd_ref = np.gradient', '''    # Fit anatomical landmarks with a damped Gauss-Newton IK update. The
    # video prior regularizes poorly observed rotations, especially the trunk.
    if refined_kinematics is not None:
        trc = refined_kinematics
        observed = np.vstack([np.interp(t_grid, trc["time"], v)
                              for name in model.marker_names for v in trc["markers"][name].T])
        x = ca.SX.sym("x", nq)
        p = model.f_markers(x)
        linearize = ca.Function("linearize", [x], [p, ca.jacobian(p, x)]).map(N+1)
        prior = q_ref.copy()
        damping = np.full(nq, 0.10)
        damping[3:6] = [0.5, 0.25, 0.5]
        for _ in range(4):
            pred, jac = linearize(q_ref)
            J = np.asarray(jac).reshape(len(observed), N+1, nq).transpose(1, 0, 2)
            JT = J.transpose(0, 2, 1)
            rhs = JT @ (observed - np.asarray(pred)).T[...,None]
            rhs += ((prior - q_ref).T * damping**2)[...,None]
            q_ref += np.linalg.solve(JT @ J + np.diag(damping**2), rhs)[:,:,0].T
        q_ref[12:14] = np.maximum(q_ref[12:14], 0.015)

    qd_ref = np.gradient''')
s=s.replace('100.0 * ca.sumsqr(np.sqrt(w_q)', '500.0 * ca.sumsqr(np.sqrt(w_q)').replace('6.0 * J_effort','1.6 * J_effort').replace('340.0 * grf_boost','900.0 * grf_boost').replace('60.0 * grf_boost','32.0 * grf_boost').replace('1.0, 1.45, 1.35','1.6, 1.35, 2.0').replace('max_iter=200, grf','max_iter=110, grf')
s=s.replace('expand=True,','expand=False,')
s=s.replace('w_opt, _ = solve_with_bounds','w_opt, stats = solve_with_bounds').replace('        f_extract =', '        print(stats["return_status"], stats["iter_count"])\n        f_extract =')
Path("v1.sh").write_text(s)
