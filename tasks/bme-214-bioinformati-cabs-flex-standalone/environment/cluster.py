import numpy as np
from trajectory import Trajectory

class Clustering:
    def __init__(self, trajectory, selection):
        """Cluster an aligned trajectory with a frame-by-contact selection matrix."""
        super().__init__()
        self.trajectory = trajectory
        self.selection = selection
        self.distance_matrix = None

    def representatives(self, k, base, bias):
        medoid_ndx, weights = self.reduce(k, base, bias)
        medoid_ndx = np.asarray(medoid_ndx)
        weights = np.asarray(weights, dtype=float)
        if medoid_ndx.shape != (k,) or medoid_ndx.dtype.kind not in 'iu':
            raise ValueError("expected k integer indices")
        if weights.shape != (k,):
            raise ValueError("expected k populations")
        model_length = len(self.trajectory.template)
        models = self.trajectory.coordinates.reshape(-1, model_length, 3)
        medoids = Trajectory(
            self.trajectory.template,
            np.array([models[medoid_ndx, :, :]]),
            [self.trajectory.headers[i] for i in medoid_ndx],
        )
        return medoids, weights

    # EDIT BELOW
    def reduce(self, k, base, bias):
        """Return k frame indices and their new base populations."""
        raise NotImplementedError
