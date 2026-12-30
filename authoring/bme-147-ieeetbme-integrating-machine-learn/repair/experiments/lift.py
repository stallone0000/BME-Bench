from pathlib import Path
s=Path('v2.sh').read_text()
s=s.replace('        q_err = Qs - q_ref','''        # Lift force and moment tracking errors to decouple the stiffness
        # of contact from the curvature of the tracking objective.
        def lift(value, initial):
            z = opti.variable(*value.shape)
            opti.subject_to(z == value)
            opti.set_initial(z, initial)
            return z
        grf_r = bw * lift(grf_r / bw, grf_target["r"] / bw)
        grf_l = bw * lift(grf_l / bw, grf_target["l"] / bw)
        q_err = Qs - q_ref''')
s=s.replace('        rate = (a_req','        rate = (a_req')
s=s.replace('        J_effort = ca.sumsqr(tau_act_mat)','        J_effort = ca.sumsqr(lift(tau_act_mat, 0.))')
s=s.replace('80.0 * ca.sumsqr(excitation)','80.0 * ca.sumsqr(lift(excitation, 0.))')
s=s.replace('max_iter=145','max_iter=115')
s=s.replace('if obs_vgrf_err > 0.10','if obs_vgrf_err > 0.055')
Path('lift.sh').write_text(s)
