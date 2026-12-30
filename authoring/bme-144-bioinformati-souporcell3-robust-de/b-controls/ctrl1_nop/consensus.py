"""Consensus genotypes and second-capture assignments."""
import numpy as np


def resolve(count, total, alt, ref, k, freq, het, ambient, rho, rate, burst, minor, prior):
    # TODO implement both readouts.
    return np.full_like(total, .5), np.full((len(alt), k*(k+1)//2), 2/(k*(k+1)))
