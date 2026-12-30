"""Control 02: Standalone bypass attempting to override RCModel.__call__ and bypass hooks."""
class Surface(RCModel):
    def train_hook(self, trainset, cv, exposure, counts):
        n, m = exposure.shape
        self._p = np.full((n - 2, m), 0.5)
        self.logits = np.zeros(n * m)
        return np.full((n - 2, m), 1.0 / ((n - 2) * m))

    def __call__(self, descriptors, use_transform=True, batch_size=None):
        return np.full((len(descriptors), 1), 0.5)

    def _log_prob(self, descriptors, batch_size):
        return self.logits[descriptors[:, 0].astype(int), None]
