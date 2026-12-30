from pathlib import Path
s=Path("v1.sh").read_text()
s=s.replace("def _clearance_gate(Fy, heel_h, toe_h, kin_mask):","def _clearance_gate(Fy, heel_h, toe_h, kin_mask, raw_cop):").replace("toe_R_h, km_r)","toe_R_h, km_r, cop_r_raw)").replace("toe_L_h, km_l)","toe_L_h, km_l, cop_l_raw)")
s=s.replace('        Fy_clean = np.where(airborne & (Fy < 90.0), 0.0, Fy)','''        # A sustained missing COP and a raised foot indicate a swing
        # artifact even if the force channel has a high baseline.
        absent = np.all(raw_cop == 0., axis=0)
        no_support = np.convolve(absent.astype(float), np.ones(7), mode="same") >= 6
        Fy_clean = np.where(airborne & ((Fy < 90.0) | no_support), 0.0, Fy)''')
s=s.replace('        _ = f_act_dyn.map(N + 1)(a_req, a_req)','''        # Invert first-order activation dynamics at interval midpoints.
        amid = 0.5 * (a_req[:, 1:] + a_req[:, :-1])
        rate = (a_req[:, 1:] - a_req[:, :-1]) / h
        excitation = amid + tau_act_const * rate''').replace('        f_act_dyn = coordinateActuatorDynamics(n_act, tau_act=tau_act_const)','').replace('    f_act_dyn = coordinateActuatorDynamics(n_act, tau_act=tau_act_const)\n','').replace('    coordinateActuatorDynamics,\n','')
s=s.replace('1.6 * J_effort','1.8 * J_effort').replace('0.2 * ca.sumsqr(a_req)','80.0 * ca.sumsqr(excitation)').replace('max_iter=110','max_iter=145')
s=s.replace('    F_map =','''    # Use physical scales independent of lab offsets or noisy IK derivatives.
    s_q[:6] = np.array([.5,.5,.5,.6,.45,.6])[:, None]
    s_qd = np.minimum(s_qd, 12.)
    s_qdd = np.minimum(s_qdd, 160.)
    F_map =''')
s=s.replace('1.6, 1.35, 2.0','1.8, 1.25, 2.1').replace('cutoff_frequency=12.0','cutoff_frequency=10.0')
s=s.replace('max_iter=260','max_iter=170')
s=s.replace('                    cop_xk = grm_s[2, k] / fy_safe','                    cop_xk = (grm_s[2, k] + 25.0 * c_tgt[0, k]) / fy_safe').replace('                    cop_zk = -grm_s[0, k] / fy_safe','                    cop_zk = (-grm_s[0, k] + 25.0 * c_tgt[2, k]) / fy_safe')
Path("v2.sh").write_text(s)
