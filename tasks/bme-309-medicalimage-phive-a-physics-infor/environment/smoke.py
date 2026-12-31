import numpy as np
from core import L
from engine import Engine
from interface import pack, decode

n = 4
args = (np.zeros((n, L)), np.full((n, 2), .2), np.ones(n), np.ones(n))
out = pack(Engine().predict_ensembles(*args), n)
print([v.shape for v in decode(out)])
