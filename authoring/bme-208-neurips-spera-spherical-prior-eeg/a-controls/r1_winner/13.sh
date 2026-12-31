python3 - <<'PY'
from pathlib import Path
p=Path('eeg/recovery.py')
s=p.read_text().replace('    # The other half of the ensemble uses the opposite residuals.\n    pairs = 16','    members = 32')
s=s.replace('self.rng.standard_normal((self.state_size, self.pairs))','self._ensemble_noise(self.state_size)')
s=s.replace('    @staticmethod\n    def _root', '''    def _ensemble_noise(self, dimension):
        draws = self.rng.standard_normal((dimension, self.members))
        draws -= draws.mean(axis=1, keepdims=True)
        return draws * np.sqrt(self.members / (self.members - 1))

    @staticmethod
    def _root''')
s=s.replace('        # its member across gates. Pairing signs gives the exact mixture mean.','        # its member across gates. Center the draws at the exact mixture mean.')
s=s.replace('self.pairs','self.members')
s=s.replace('self.rng.standard_normal((measurement_process.shape[1], self.members))','self._ensemble_noise(measurement_process.shape[1])')
s=s.replace('self.rng.standard_normal((2, self.members))','self._ensemble_noise(2)')
s=s.replace('self.rng.standard_normal((self.length, self.members))','self._ensemble_noise(self.length)')
s=s.replace('noise_std[:, None] * self.rng.standard_normal(\n            (len(measurement), self.members))','noise_std[:, None] * self._ensemble_noise(len(measurement))')
s=s.replace('        self.residual = deviations[-state:].copy()', '        deviations -= deviations.mean(axis=1, keepdims=True)\n        self.residual = deviations[-state:].copy()')
s=s.replace('wave = field @ np.concatenate((clean_mean + clean_noise,\n                                       clean_mean - clean_noise)).transpose(0, 2, 1)', 'wave = field @ (clean_mean + clean_noise).transpose(0, 2, 1)')
p.write_text(s)
PY
