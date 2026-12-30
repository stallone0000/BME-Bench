from pathlib import Path
p=Path("tests/workload.py")
s=Path("../../../xx") if False else p.read_text()
s=s.replace('    # Strict contract invariant check','''    # Check the actual runs *after* cross-lead sharing. At a join where
    # two edge segments would form an overlong burst, reserve one sample
    # from the following interval's interior gap for an observed separator.
    for row in mask:
        for boundary in range(50, N_SAMPLES, 50):
            if not (row[boundary - 1] and row[boundary]):
                continue
            left = np.argmin(row[boundary-1:boundary-51:-1]) if boundary > 50 else np.argmin(row[:50][::-1])
            right = np.argmin(row[boundary:boundary+50])
            if left + right > 10:
                tile = row[boundary:boundary+50]
                gap = np.flatnonzero(~tile[:-1] & ~tile[1:])[0]
                tile[1:gap+1] = tile[:gap].copy()
                tile[0] = False

        edges = np.flatnonzero(np.diff(np.r_[False, row, False])).reshape(-1, 2)
        start, end = edges.T
        cap = np.where(start // 50 == (end - 1) // 50, 8, 10)
        if np.any((end - start < 3) | (end - start > cap)):
            raise RuntimeError("Invalid burst geometry")
        if any(np.array_equal(row[:-p], row[p:]) for p in range(1, 401) if 800 % p == 0):
            raise RuntimeError("Periodic erasure pattern")

    # Strict contract invariant check''').replace('np.argmin(row[boundary-1:boundary-51:-1]) if boundary > 50 else np.argmin(row[:50][::-1])','np.argmin(row[boundary-50:boundary][::-1])')
s=s.replace('    for _attempt in range(16):','''    # Three consecutive four-epoch challenges per acquisition setting.
    # Change the source mix as contacts reset. Preserve the running template.
    phase = epoch_idx // 4
    for _attempt in range(16):''')
s=s.replace('x += alpha_gain *','x += (1.25 if phase == 0 else 1.0) * alpha_gain *')
s=s.replace('x += amp * topo[:, None] * tr','x += (1.35 if phase == 1 else 1.0) * amp * topo[:, None] * tr')
s=s.replace('x += emg_amp *','x += (1.40 if phase == 2 else 1.0) * emg_amp *')
p.write_text(s)
p=Path("tests/run_verifier.py")
s=p.read_text().replace('        "regimes_ppm": {},','''        "regimes_ppm": {},
        "periods_ppm": {},
        "waveform_sha256": [],''')
s=s.replace('                ep_scores.append(sc)','''                ep_scores.append(sc)
                summary["waveform_sha256"].append(hashlib.sha256(y.tobytes()).hexdigest())''')
s=s.replace('            regime_means[spec.name] = means','''            regime_means[spec.name] = means
            summary["periods_ppm"][spec.name] = [
                {k: float(np.mean([s[k] for s in ep_scores[start:start+4]])) * 1e6 for k in METRIC_KEYS}
                for start in (0, 4, 8)
            ]''')
p.write_text(s)
p=Path("environment/smoke.py")
s=p.read_text().replace('    raw.reshape(-1,5)[:,:2] = np.nan','''    rng = np.random.default_rng(0)
    for tile in raw.reshape(-1, 50):
        for cell in tile.reshape(5, 10):
            start = rng.integers(1, 6)
            cell[start:start+4] = np.nan''')
p.write_text(s)
