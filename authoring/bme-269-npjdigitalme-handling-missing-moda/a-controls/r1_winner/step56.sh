python3 - <<'PY'
p='survival.py'
s=open(p).read().replace('    offset, loading, cross, local_minor, noise, _, broad = model','    offset, loading, cross, local_minor, noise, rate, broad = model')
s=s.replace('''        precision = probability / noise + (1 - probability) / (4 * broad)
        system = local_cov * (available[:, None, :] & available[:, :, None])
        diagonal = np.arange(len(offset))
        system[:, diagonal, diagonal] += 1 / precision
        update = np.linalg.solve(system, residual[..., None])[..., 0]''','''        system = local_cov * (available[:, None, :] & available[:, :, None])
        diagonal = np.arange(len(offset))
        base = system[:, diagonal, diagonal].copy()
        for _ in range(2):
            measurement = 1 / (probability / noise + (1 - probability) / (4 * broad))
            system[:, diagonal, diagonal] = base + measurement
            inverse = np.linalg.inv(system)
            update = (inverse @ residual[..., None])[..., 0]
            marginal = 1 / inverse[:, diagonal, diagonal]
            cavity_variance = np.maximum(marginal - measurement, 0)
            probability, _ = _mixture(update * marginal, noise + cavity_variance, broad + cavity_variance, rate)
        measurement = 1 / (probability / noise + (1 - probability) / (4 * broad))
        system[:, diagonal, diagonal] = base + measurement
        update = np.linalg.solve(system, residual[..., None])[..., 0]''')
open(p,'w').write(s)
PY
