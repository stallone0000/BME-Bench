from pathlib import Path
s=Path('v2.sh').read_text()
i=s.index('    # 2. Hampel')
j=s.index('    # 3. Whole-body', i)
s=s[:i]+'''    # Fit the force samples on the collocation mesh. Isolated sensor
    # spikes get bounded influence without smearing short braking impulses.
    A = np.stack([np.interp(t_src, t_grid, row) for row in np.eye(len(t_grid))], axis=1)
    D = np.diff(np.eye(len(t_grid)), n=2, axis=0)
    grf_clean = {}
    for side, g in grf_raw.items():
        g[1] = np.maximum(0., g[1])
        est = []
        for c, y in enumerate(g):
            w = np.ones_like(y)
            # More regularization in the noisy vertical force channel.
            penalty = (0.12 if c == 1 else 0.018) * D.T @ D
            for _ in range(3):
                AtW = A.T * w
                z = np.linalg.solve(AtW @ A + penalty, AtW @ y)
                scale = (0.075 if c == 1 else 0.04) * model.bw_N
                w = np.minimum(1., scale / np.maximum(np.abs(A @ z - y), 1e-8))
            est.append(z)
        grf_clean[side] = np.stack(est)
        grf_clean[side][1] = np.maximum(0., grf_clean[side][1])

''' +s[j:]
s=s.replace('from scipy.signal import medfilt\n','').replace('Hampel spike rejection','robust mesh projection').replace('    n_src = len(t_src)\n','')
s=s.replace('        absent = np.all(raw_cop == 0., axis=0)','        absent = np.all(raw_cop == 0., axis=0) & (Fy < 140.0)').replace('((Fy < 90.0) | no_support)','((Fy < 90.0) | (absent & no_support))')
s=s.replace('if obs_vgrf_err > 0.10','if obs_vgrf_err > 0.060')
Path('v3.sh').write_text(s)
