from pathlib import Path
s=Path('v3.sh').read_text()
i=s.index('        # Kinematics can lag')
j=s.index('        return detect_stance',i)
s=s[:i]+'''        # A loaded impact outranks the lagging kinematic clearance estimate.
        Fy_clean = np.where(airborne & (Fy < 90.0), 0.0, Fy)
''' +s[j:]
s=s.replace('kin_mask, raw_cop):','kin_mask):').replace('km_r, cop_r_raw)','km_r)').replace('km_l, cop_l_raw)','km_l)')
i=s.index('    # Self-consistency check')
j=s.index('    rxn_eval =',i)
s=s[:i]+'''    # Check the actual nonlinear dynamics, including large transient
    # shear errors that can dominate the peak knee moment.
    eval_leg = str(trial_meta["eval_leg"]).lower()

    def evaluate(q, qd, qdd):
        d = model.eval_dynamics_numpy(q, qd, qdd, v_belt_xz=v_belt_xz, k_scale=1.0, y_floor=0.0)
        err = (d[f"grf_{eval_leg}"] - grf_target[eval_leg]) / bw
        force_fit = np.max(np.abs(err)) + np.mean(np.abs(err))
        res = np.mean(np.linalg.norm(d["pelvis_residual_moment"], axis=0))
        floor = float(np.min(d["foot_origins"][[1, 4, 7, 10], :]))
        return d, force_fit + 0.04 * res + max(0., 0.002 - floor) * 100.

    dyn, defect = evaluate(q_opt, qd_opt, qdd_opt)
    if defect > 0.14:
        # Continue from a physically plausible solution with stronger GRF
        # tracking. Retain the original iterate if the fit deteriorates.
        alt = _solve_lifted(q_opt, qd_opt, qdd_opt, max_iter=85, grf_boost=2.2)
        dyn2, defect2 = evaluate(*alt)
        if defect2 < defect and np.min(dyn2["foot_origins"][[1, 4, 7, 10], :]) >= 0.:
            q_opt, qd_opt, qdd_opt = alt
            dyn = dyn2

''' +s[j:]
Path("v4.sh").write_text(s)
