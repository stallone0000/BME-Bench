from pathlib import Path
path = Path('trajectory.py')
prefix = path.read_bytes().split(b'    # EDIT BELOW\n', 1)[0] + b'    # EDIT BELOW\n'
path.write_bytes(prefix + b'''    def profiles(self, probabilities):
        """Return state means, mean excursions and displacement correlations."""
        n = len(self.template)
        frames = self.coordinates.reshape(-1, n, 3)
        means = (probabilities @ frames.reshape(len(frames), -1)).reshape(-1, n, 3)
        excursions = np.empty(means.shape[:2])
        correlations = np.empty((len(means), n, n))
        for state, (mean, weights) in enumerate(zip(means, probabilities)):
            displacement = frames - mean
            excursions[state] = weights @ np.linalg.norm(displacement, axis=2)
            scaled = displacement * np.sqrt(weights)[:, None, None]
            by_residue = scaled.transpose(1, 0, 2).reshape(n, -1)
            correlations[state] = by_residue @ by_residue.T
        return means, excursions, correlations
''')
