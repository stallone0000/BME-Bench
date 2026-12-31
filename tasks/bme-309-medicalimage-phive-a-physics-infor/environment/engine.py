"""Panel inference."""

from Model import Encoder_Model


class Engine:
    def predict_ensembles(self, y, tissue, gain, sigma):
        """Return a list of (weight, K, z, logvar) tuples."""
        k = 6
        model = Encoder_Model(k)
        return [(1., k, *model.forward(y, tissue, gain, sigma))]
