from pathlib import Path
p=Path('tests/worker_harness.py')
s=p.read_text()
s=s[:s.index('                # Instrument')] + '''                packet = engine.reconstruct(depth, rgb, K, prior)

''' + s[s.index('                if (hashlib'):]
s=s.replace('"track_poses": poses1.astype(np.float64),','"scan": packet[3],')
p.write_text(s)
p=Path('tests/run_grader.py')
s=p.read_text().replace('2026123107','31012721').replace('invariants(poses, depth, rgb):','invariants(poses, depth, rgb, scan):').replace('("depth", depth, (H_EVAL','("scan", scan, (N_FRAMES, 2, 3)),\n                             ("depth", depth, (H_EVAL')
s=s.replace('    eye3 = np.eye(3)','''    if np.max(np.abs(scan[0])) > 1e-5 or np.max(np.abs(scan)) > 2.0:
        errors.append("scan reference or bounds")
    # Increasing read time must not overtake the moving projection.
    for phase in (-1., 1.):
        velocity = scan[:, 0] + 2 * phase * scan[:, 1]
        if np.max(np.linalg.norm(velocity, axis=1)) > 4.:
            errors.append("scan speed bound")

    eye3 = np.eye(3)''')
s=s.replace('rgb_pred, burst):','rgb_pred, burst, scan):').replace('exact 5','exact 6').replace('    return {\n        "position_mm"', '''    phase = np.linspace(-1., 1., H_EVAL)
    delta = np.column_stack([phase, phase**2]) @ (scan[1:] - burst['scan_gt'][1:])
    return {
        "scan_mm": float(np.linalg.norm(delta, axis=2).mean()),
        "position_mm"''').replace('LIMITS = {\n    "position_mm"', 'LIMITS = {\n    "scan_mm": 0.1,\n    "position_mm"')
s=s.replace('invariants(poses_p, depth_p, rgb_p)', 'invariants(poses_p, depth_p, rgb_p, resp["scan"])').replace('rgb_p, burst)', 'rgb_p, burst, resp["scan"])').replace('resp["depth"], resp["rgb"])','resp["depth"], resp["rgb"], resp["scan"])').replace('resp["rgb"], b_burst)', 'resp["rgb"], b_burst, resp["scan"])')
s=s.replace('rgb_p.copy())','rgb_p.copy(), resp["scan"].copy())').replace('p0, d0, c0 =','p0, d0, c0, s0 =').replace('max_rgb_diff = 0.0','max_rgb_diff = max_scan_diff = 0.0').replace('                        max_rgb_diff = max(','''                        max_scan_diff = max(max_scan_diff, float(np.max(np.abs(resp2["scan"] - s0))))
                        max_rgb_diff = max(''').replace('max_rgb_diff <= 1e-6)', 'max_rgb_diff <= 1e-6 and max_scan_diff <= 1e-6 and not worker2.stdout_bytes)').replace('rgb={max_rgb_diff:.2e}', 'rgb={max_rgb_diff:.2e} scan={max_scan_diff:.2e}')
p.write_text(s)
