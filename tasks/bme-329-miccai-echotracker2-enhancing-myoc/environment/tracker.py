"""Numerical replacement for the local correlation encoder and temporal mixer."""
import numpy as np


class Tracker:
    def joint_refine(self, iteration, pos_guess, q_frame, sources, corrs_pyr):
        rel_pos_forward = np.diff(pos_guess, axis=0, append=pos_guess[-1:])
        rel_pos_backward = np.diff(pos_guess, axis=0, prepend=pos_guess[:1])
        # Implement the residual prediction here.
        return np.zeros_like(pos_guess)
