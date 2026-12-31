"""Control 3: Decoupled per-voxel L2 engine with fixed K=6."""
from Model import Encoder_Model


class Engine:
    def predict_ensembles(self, y, tissue, gain, sigma):
        k = 6
        model = Encoder_Model(k)
        z, logvar = model.forward(y, tissue, gain, sigma)
        return [(1.0, k, z, logvar)]
