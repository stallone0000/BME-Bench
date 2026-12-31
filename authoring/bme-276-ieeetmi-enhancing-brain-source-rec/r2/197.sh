python3 - <<'PY'
from pathlib import Path
p=Path('unet.py');s=p.read_text()
ix=s.index('    def run(self):')
s=s[:ix]+'''    def reconcile_mixture(self, result, centres):
        direction = result.sum(axis=1)
        direction /= np.maximum(np.linalg.norm(direction, axis=1, keepdims=True), 1e-15)
        magnitude = np.maximum(np.einsum('bnc,bc->bn', result, direction), 0)
        norm = np.linalg.norm(magnitude, axis=1)
        shape = magnitude / np.maximum(norm[:, None], 1e-15)

        # Reconcile the signed direction with the effective field of the
        # posterior spatial profile, using the recovered clean channels.
        field = self.flat[0] + self.blend*(self.flat[1]-self.flat[0])
        response = (shape @ field).reshape(self.events, self.channels, 3)
        design = np.empty((self.events, self.channels, 5))
        for index, rows in enumerate(self.segments):
            design[rows, :, :3] = response[rows] * (self.gain[index]/self.profile)[None, :, None]
            design[rows, :, 3:] = self.nuisance(index)
        _, coeff, _ = _linear_fit(design, self.weight, self.y)
        fitted = coeff[:, :3]*self.scale[:, None]
        fitted_norm = np.linalg.norm(fitted, axis=1)
        fitted *= (np.minimum(fitted_norm, 1.6) / np.maximum(fitted_norm, 1e-15))[:, None]
        moment = .65*norm[:, None]*direction + .35*fitted
        size = np.linalg.norm(moment, axis=1)
        moment *= (np.clip(size, .12, 1.65) / np.maximum(size, 1e-15))[:, None]
        result = shape[..., None] * moment[:, None]
        missing = norm < 1e-15
        result[missing, centres[missing], 0] = .60
        return result

''' + s[ix:]
start=s.index('        result = self.posterior(centres, costs)')
end=s.index('\n\ndef _signal_covariance',start)
s=s[:start]+'''        return self.reconcile_mixture(self.posterior(centres, costs), centres)
''' + s[end:]
p.write_text(s)
PY
PYTHONPATH=/workspace OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python3 /tmp/check_eeg.py
