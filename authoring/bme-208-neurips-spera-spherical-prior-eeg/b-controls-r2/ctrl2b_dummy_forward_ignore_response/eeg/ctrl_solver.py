import numpy as np

def recover_gate(net, record, G):
    C = G.shape[0]
    L = 10
    g = int(record["gap"][0])
    wave = np.zeros((1, C, L), dtype=np.float64)
    clock = np.full((1, g + 1), 1.0 / (g + 1), dtype=np.float64)
    contact = np.full((1, C + 1), 1.0 / (C + 1), dtype=np.float64)
    return wave, clock, contact
