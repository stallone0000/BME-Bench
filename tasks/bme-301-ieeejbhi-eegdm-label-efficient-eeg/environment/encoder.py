from pathlib import Path
import json
import numpy as np
import torch
from model.diffusion_model import Wavenet
from model.classifier import LatentActivityExtractor, LatentActivityReducer
from model.util import div_100_staged_mu_law


def network():
    return Wavenet(d_model=8, d_state=16, n_layer=3, d_cond=24,
                   d_cond_embed=16, n_class=8, kernel_init="diag-lin")


class Encoder:
    def __init__(self):
        with torch.random.fork_rng():
            model = network()
        data = json.loads(Path(__file__).with_name("weights.json").read_text())
        model.load_state_dict({k: torch.tensor(v) for k, v in data.items()})
        self.extract = LatentActivityExtractor(model.eval(), diffusion_t=1,
                                               query=["gate", "gate"])
        self.pool = LatentActivityReducer(query=["gate", "gate"],
                                          reduce=["mean", "std"],
                                          window_size=4, window_step=4)

    @torch.no_grad()
    def __call__(self, uv):
        x = div_100_staged_mu_law(np.asarray(uv, dtype=np.float32))
        assert x.shape[1:] == (8, 1000)
        tokens = []
        for chunk in torch.from_numpy(x).split(8):
            z = self.pool(self.extract((chunk,)))
            tokens.append(z[:, :, 0].numpy())
        return np.concatenate(tokens)
