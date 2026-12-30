"""Standalone bypass ignoring network layers."""
import numpy as np

def contributions(net, query):
    q = np.asarray(query, dtype=np.float64)
    return np.zeros_like(q)
