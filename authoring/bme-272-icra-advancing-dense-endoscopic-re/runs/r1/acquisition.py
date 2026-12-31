from pathlib import Path
p=Path('tests/synth_endoscope.py')
s=p.read_text().replace('def _intersect_rays(surface, R, t, K,','def _intersect_rays(surface, R, t, K, scan,')
s=s.replace('C = -R.T @ t  # camera center in world','''phase = 2 * ys / (h - 1) - 1
    C = -(t + np.stack([phase, phase**2], -1) @ scan) @ R''')
s=s.replace('np.full((h, w), surface.z_mean - C[2], dtype=np.float64)','surface.z_mean - C[..., 2]')
for j in range(3):
 s=s.replace(f'C[{j}]', f'C[..., {j}]')
s=s.replace('        # Ray-surface intersection','''        # Encoder sample at mid-scan. A short arrest or reversal can occur
        # within an exposure train. Use independently varying scan curvature.
        scan = np.zeros((N_FRAMES, 2, 3))
        phase = np.linspace(-1., 1., H_EVAL)
        timeline = np.column_stack([phase, phase**2])
        sweep = np.diff(centers, axis=0)
        onset = rng.integers(2, 6)
        for j in range(1, N_FRAMES):
            scale = 1.25 if regime["steep"] or regime["outlier_cluster"] else 1.
            vibration = rng.normal(size=3) * (.32 if j < onset else .51)
            scan[j, 0] = np.clip(-.26 * poses_gt[j,:3,:3] @ sweep[j-1] + vibration, -1., 1.)
            scan[j, 1] = np.clip(rng.normal(size=3) * scale * (.12 if j < onset else .26), -.53, .53)
        # Ray-surface intersection''').replace('_intersect_rays(surface, R, tv, K)','_intersect_rays(surface, R, tv, K, scan[t])')
s=s.replace('            pc = anchor_pts @ R.T + tv','''            mid = anchor_pts @ R.T + tv
            pc = mid
            # Solve for the acquisition row, including axial motion.
            for _ in range(10):
                row = K[1, 1] * pc[:, 1] / pc[:, 2] + K[1, 2]
                phase_at_row = np.clip(2*row/(H_EVAL-1)-1, -1, 1)
                pc = mid + np.column_stack([phase_at_row, phase_at_row**2]) @ scan[t]''')
s=s.replace('C = -R.T @ poses_gt[t, :3, 3]', 'C = -((poses_gt[t, :3, 3] + timeline @ scan[t]) @ R)[:, None, :]').replace('C[None, None, :] - pws[t]', 'C - pws[t]').replace('L_pos[None, None, :] - pws[t]', 'L_pos - pws[t]')
s=s.replace('        for t in range(N_FRAMES):\n            spec_rgb', '''        # Off-axis lamp shading changes when the exposure controller
        # switches operating point. Spatial gain is common to the channels.
        shading = np.stack([un, vn, r2-.65, un*vn, un*un-vn*vn], axis=-1)
        field = rng.normal(size=(2,5))
        balance = rng.normal(size=(2,3))
        switch = rng.integers(2, 6)
        for t in range(N_FRAMES):
            k = int(t >= switch)
            radiance = rgbs_true[t]
            if t:
                strength = 1.35 if regime['gain_span'] > .2 else 1.
                coeff = (field[k] + rng.normal(size=5)*.5) * [.075,.075,.060,.04,.04] * strength
                wb = np.clip(balance[k]*.055 + rng.normal(size=3)*.025, -.15, .15)
                radiance = radiance * np.exp(np.clip(shading @ coeff, -.48, .48)[...,None] + wb)
            spec_rgb''').replace('gains[t] * rgbs_true[t]', 'gains[t] * radiance')
s=s.replace('            "poses_gt": poses_gt','            "scan_gt": scan,\n            "poses_gt": poses_gt').replace('2026123107','31012721')
p.write_text(s)
