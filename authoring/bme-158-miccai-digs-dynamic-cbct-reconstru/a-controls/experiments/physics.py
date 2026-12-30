from pathlib import Path
p=Path("tests/phantom_sim.py")
s=p.read_text().replace("phi_0(D^-1(x, t))","phi_0(D^-1(x,t))/det K(D^-1(x,t),t)").replace('        return x0\n','''        # Recompute at the converged footpoint even if Newton used its full budget.
        _, dv = self._spatial_modes_and_grads(x0, dtype=torch.float32)
        K = eye + torch.einsum("m,pmij->pij", a, dv)
        det = torch.sum(K[:, 0] * torch.linalg.cross(K[:, 1], K[:, 2]), dim=1)
        if not (det > 0).all():
            raise ValueError("Folded material map in reference")
        return x0, det
''').replace('n_iter: int = 6) -> torch.Tensor','n_iter: int = 6) -> Tuple[torch.Tensor, torch.Tensor]').replace('x0 = self.inverse_warp','x0, det = self.inverse_warp').replace('mu = self.reference_attenuation(x0)','mu = self.reference_attenuation(x0) / det')
i=s.index('    # Pick angles')
j=s.index('    # 2. Build',i)
s=s[:i]+'''    # Test the transported volume away from the instantaneous training ray.
    held_angles = angles[0] + ((np.interp(ts_held, ts, angles) - angles[0]
                               + 0.37 * arc_rad) % arc_rad)

'''+s[j:]
s=s.replace('    raw_projs = np.zeros','    trapped = np.zeros_like(H0)\n    raw_projs = np.zeros')
i=s.index('        H0 = r0')
j=s.index('        raw_projs[k]',i)
s=s[:i]+'''        # Dose-dependent collection efficiency and charge sharing. Trap occupancy
        # follows deposited dose even when either electronic lag bank resets.
        load = 0.65 * trapped + 0.35 * trapped.mean(axis=0, keepdims=True)
        eta = 1.0 / (1 + (0.14 + 0.18 * fk) * load)
        q = eta * Xk / (1 + 0.095 * Xk)
        shared = 0.84 * q + 0.16 * _scatter_convolve(q)
        trapped = 0.92 * trapped + 0.08 * Xk
        H0 = r0 * H0 + (1.0 - r0) * shared
        H1 = r1 * H1 + (1.0 - r1) * shared
        eps = rng.normal(0.0, sigma_e / i0, size=(H, W))
        Yk = (1.0 - b0 - b1) * shared + b0 * H0 + b1 * H1 + eps
'''+s[j:]
# New cohort
import re
s=re.sub('seed=(\\d+),',lambda m: f'seed={int(m[1])+20400},',s)
p.write_text(s)
p=Path('solution/solve.sh')
s=p.read_text().replace('                opacities=dn.contiguous(),\n                scales=sc.contiguous(),','''                opacities=(dn if K is None else dn / torch.linalg.det(K)[:, None].clamp_min(0.15)).contiguous(),
                scales=sc.contiguous(),''')
s=s.replace("        self.history = None","        self.history = None\n        self.dose = 0.")
s=s.replace('        mixed = flux/np.median(monitor)','''        # Deconvolve charge sharing before undoing nonlinear collection.
        if self.mix.sum() > 0:
            q = flux
            for _ in range(6):
                q = (flux-.16*gaussian_filter(q, 2, radius=4, mode="mirror"))/.84
            load = .65*self.dose + .35*np.mean(self.dose, axis=0)
            eta = 1/(1+(.14+.18*soft)*load)
            flux = np.clip(q / np.maximum(eta-.095*q,.25), 0, 2)
            self.dose = .92*self.dose + .08*flux
        mixed = flux/np.median(monitor)''')
s += '''
# Apply the same transport to both integrated CUDA paths, including Python covariance.
sed -i '/= pc.deformation(means3D, .*\|= pc.deformation(means3D, viewpoint_camera.t)/ {
    /, jacobians =/a\            density = density / torch.linalg.det(jacobians)[:, None]
}' /workspace/cbct4d/gaussian/render_query.py
'''
p.write_text(s)
p=Path('tests/run_verifier.py')
s=p.read_text().replace('    means_def = (xyz_t + d_t).contiguous()\n    L0','    dens_t = dens_t / torch.linalg.det(K_t)[:, None]\n    means_def = (xyz_t + d_t).contiguous()\n    L0').replace('            opacities=dens_t,','            opacities=(dens_t / torch.linalg.det(K_t)[:, None]).contiguous(),')
s=s.replace('    abs_sum = 0.0\n    count = 0','    errors = []').replace('        abs_sum += float(np.sum(np.abs(r_hat - r_ref)))\n        count += r_hat.size\n    return abs_sum / max(count, 1)','''        errors.append(np.mean(np.abs(r_hat - r_ref)))
    return float(np.max(np.convolve(errors, np.ones(5)/5, mode="valid")))''')
s=s.replace('            results_cases.append(case_rec)','            results_cases.append(case_rec)\n            print(json.dumps(case_rec), flush=True)')
p.write_text(s)
