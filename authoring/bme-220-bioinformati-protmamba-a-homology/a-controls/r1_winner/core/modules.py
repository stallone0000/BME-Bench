"""Modified positional front end with a reduced numerical calibration block."""
import torch
import torch.nn as nn
import numpy as np

class PositionBlock(nn.Module):
    def __init__(
            self,
            d_model: int,
            n_layer: int,
            vocab_size: int,
            max_position_embeddings: int,
            device=None,
            dtype=None,
    ) -> None:
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, d_model // 2, **factory_kwargs)
        self.position_embedding = nn.Embedding(max_position_embeddings, d_model - d_model // 2, **factory_kwargs)

    def forward(self, input_ids, position_ids):
        hidden_states = torch.cat([self.embedding(input_ids), self.position_embedding(position_ids), ], -1)
        return hidden_states


LANES = 12


@torch.no_grad()
def calibrate(ids, positions, key):
    """Frozen calibration weights. Last dimension is X, A[3], B[3], C[3]."""
    torch.manual_seed(key)
    rng = np.random.Generator(np.random.PCG64(key))
    model = PositionBlock(32, 1, 38, 1025, dtype=torch.float64)
    for p in model.parameters():
        p.copy_(torch.from_numpy(rng.standard_normal(tuple(p.shape))))
    z = model(torch.from_numpy(ids), torch.from_numpy(positions)).numpy()
    # Short causal convolution followed by input-selective projections.
    z[2:] += 0.23 * z[:-2].copy()
    z[1:] -= 0.41 * z[:-1].copy()
    h = (z @ (rng.standard_normal((32, LANES * 8)) / 6)).reshape(-1, LANES, 8)
    x = 6.9 * np.tanh(h[..., :1])
    a = np.exp(-np.exp(0.65 * np.tanh(h[..., 1:2])) * [0.24, 0.045, 0.007])
    b = h[..., 2:5]
    c = h[..., 5:]
    for v in (b, c):
        v /= np.maximum(1.e-10, np.linalg.norm(v, axis=-1, keepdims=True))
    return np.ascontiguousarray(np.concatenate([x, a, b, c], axis=-1))


def compress(ids, positions, key):
    """Return the packed activation archive as bytes."""
    from .replay import archive

    return archive(calibrate(ids, positions, key), ids)
