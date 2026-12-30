import numpy as np
import torch
from bench import WeightMapGenerator, apply, instrument, read_map, read_signal

if __name__ == "__main__":
    torch.manual_seed(0)
    torch.set_num_threads(1)
    t = np.arange(300) / 30
    reference = np.zeros((8, 8), bool)
    reference[::2, ::2] = True
    response = np.array([0.3, 1.0, 0.5])
    d = np.sin(2 * np.pi * 1.3 * t)[:, None, None] * (~reference) * 0.005
    rgb = (np.rint(4095 * 0.5 * np.exp(-d[..., None] * response)) / 4095).astype("f")
    front, codec = WeightMapGenerator().eval(), instrument()
    logits, x = apply(front, codec, rgb, reference, response, np.zeros(300))
    g = read_map(front, logits, reference)
    y, labels = read_signal(codec, x)
    print("Map, reconstruction and index shapes", g.shape, y.shape, labels.shape)
