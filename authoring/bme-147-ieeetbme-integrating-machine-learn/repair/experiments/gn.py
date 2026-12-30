from pathlib import Path
s=Path("v2.sh").read_text()
s=s.replace('        J_pen = ca.sumsqr(pen_pos / 0.01)','')
s=s.replace('            return (2.0 * delta) * ca.sum1(ca.sum2(ca.sqrt(mat**2 + delta**2) - delta))','            return mat * ca.sqrt(2.0 * delta / (ca.sqrt(mat**2 + delta**2) + delta))')
s=s[:s.index('        J_grf =')] + '''        cop_errors = []
''' +s[s.index('        for side, grf_s, grm_s in'):]
s=s.replace('                    J_cop += wk * (ez**2 + ex**2)','                    cop_errors.extend([np.sqrt(wk)*ez, np.sqrt(wk)*ex])').replace('                        J_cop_mono += f_cop_mono(pair, ca.DM([1.0]))','                        cop_errors.append(ca.fmin(pair[1] - pair[0], 0))')
s=s[:s.index('        J_res =')]+'''        weighted = [
            (500., np.sqrt(w_q) * q_err / s_q),
            (9., (Qds - qd_ref) / s_qd),
            (1.6, Qdds_sc),
            (10., (Qdds[:, 1:] - Qdds[:, :-1]) / s_qdd),
            (900. * grf_boost, _pseudo_huber(grf_axis_w * grf_err_r)),
            (900. * grf_boost, _pseudo_huber(grf_axis_w * grf_err_l)),
            (32. * grf_boost, ca.vertcat(*cop_errors)),
            (65., pen_pos / .01),
            (28., r_pel[3:6, :] / .04),
            (34., r_pel[:3, :] / .04),
            (1.8, tau_all[act_joint_idx, :] / tau_scale_15),
            (80., excitation),
            (3.5, (grf_r[:, 1:] - grf_r[:, :-1]) / bw),
            (3.5, (grf_l[:, 1:] - grf_l[:, :-1]) / bw),
            (25., offset_ty),
        ]
        residual = ca.vertcat(*(np.sqrt(h*w) * ca.vec(r) for w,r in weighted))
        opti.minimize(ca.sumsqr(residual))
''' +s[s.index('        opti.set_initial(offset_ty'):]
s=s.replace('            hessian_approximation="limited-memory",','            residual=residual,').replace('max_iter=145','max_iter=40').replace('max_iter=170','max_iter=60')
s=s.replace('    solve_with_bounds,\n','')
p=next(Path('../../../tasks').glob('bme-147-*/environment/gait_dynamics/direct_collocation/utils_ocp.py')).read_text()
p=p[p.index('def solve_with_bounds('):].replace('    hessian_approximation: str = "limited-memory",','    residual=None,')
p=p.replace('    s_opts = {','''    # Use a positive Gauss-Newton approximation to the Lagrangian Hessian.
    jr = ca.jacobian(residual, opti.x)
    sigma = ca.MX.sym("sigma")
    lm = ca.MX.sym("lam", new_g.numel())
    hess = ca.Function("gn", [opti.x, opti.p, sigma, lm],
                       [ca.triu(sigma * (2 * jr.T @ jr + 0.01 * ca.MX.eye(opti.nx)))])
    s_opts = {''').replace('        "ipopt.hessian_approximation": hessian_approximation,','        "hess_lag": hess,')
s=s.replace('def _precondition_ml_grf(',p+'\n\ndef _precondition_ml_grf(')
Path("gn.sh").write_text(s)
