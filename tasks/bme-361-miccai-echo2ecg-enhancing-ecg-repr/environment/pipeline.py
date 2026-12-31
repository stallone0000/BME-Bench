import numpy as np
import torch
from processing import Normalisation, encode
from EchoViewAggregator import EchoViewAggregator


def pool(tokens, pad):
    x = np.concatenate((tokens, np.ones_like(tokens[..., :1])), axis=-1)
    with torch.no_grad():
        return EchoViewAggregator()(torch.as_tensor(x, dtype=torch.double),
                                    torch.as_tensor(pad, dtype=torch.double)).numpy()[:, 1:3]


def prepare(x):
    norm = Normalisation()
    return np.stack([norm(row.reshape(12, -1)) for row in x]).reshape(x.shape)


