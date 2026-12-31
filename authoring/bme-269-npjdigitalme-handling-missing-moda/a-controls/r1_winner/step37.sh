python3 - <<'PY'
p='survival.py'
s=open(p).read().replace('rank = min(5, np.count_nonzero(eigenvalue > 2.9 * floor))','rank = min(4, np.count_nonzero(eigenvalue > 4.5 * floor))')
s=s.replace('    scale = np.maximum(_mad(residual[active]), 0.012)','    sample = residual[active] if active.sum() >= 8 else residual\n    scale = np.maximum(_mad(sample), 0.012)')
s=s.replace('    left, singular, _ = np.linalg.svd','    left, _, _ = np.linalg.svd')
s=s.replace('                for _ in range(4):\n                    start_mask = mask & (rng.random(mask.shape) > 0.24)','                for drop in (0.18, 0.24, 0.30, 0.35, 0.40, 0.45, 0.48, 0.50):\n                    start_mask = mask & (rng.random(mask.shape) > drop)')
open(p,'w').write(s)
PY
