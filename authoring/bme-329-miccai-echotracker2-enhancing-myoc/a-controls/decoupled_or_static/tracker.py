import numpy as np


class Tracker:
    def joint_refine(self,iteration,pos_guess,q_frame,sources,corrs_pyr):
        level = int(iteration<2)
        delta = corrs_pyr[level][0][...,:2].copy() * (2**level)
        delta[q_frame] = 0
        return np.clip(pos_guess+delta,0,127)-pos_guess
