python3 - <<'PY'
p='survival.py'
s=open(p).read()
a=s.index('        for _ in range(2):\n            measurement')
b=s.index('        update = np.linalg.solve(system',a)
s=s[:a]+'''        measurement = 1 / (probability / noise + (1 - probability) / (4 * broad))
        # Recheck faults with the full local covariance, then match each
        # clean/fault mixture's conditional mean with a Gaussian update.
        for _ in range(2):
            system[:, diagonal, diagonal] = base + measurement
            inverse = np.linalg.inv(system)
            update = (inverse @ residual[..., None])[..., 0]
            marginal = 1 / inverse[:, diagonal, diagonal]
            cavity_variance = np.maximum(marginal - measurement, 0)
            probability, _ = _mixture(update * marginal, noise + cavity_variance, broad + cavity_variance, rate)
            reliability = probability / (noise + cavity_variance) + (1 - probability) / (4 * broad + cavity_variance)
            measurement = 1 / reliability - cavity_variance
        system[:, diagonal, diagonal] = base + measurement
'''+s[b:]
open(p,'w').write(s)
PY
