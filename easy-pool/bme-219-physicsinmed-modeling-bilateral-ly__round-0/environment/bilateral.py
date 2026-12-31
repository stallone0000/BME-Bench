"""Paired binary state model."""
import numpy as np
from unilateral import Unilateral


class Bilateral:
    def __init__(self, parameters):
        self.ipsi, self.contra = map(Unilateral, parameters)

    def state_dist(self):
        ipsi_state_dist = self.ipsi.state_dist()
        contra_state_dist = self.contra.state_dist()
        result = np.outer(ipsi_state_dist, contra_state_dist)
        return result

    def posterior_state_dist(self, diagnosis_given_state):
        given_state_dist = self.state_dist()
        # matrix with P(Zi=zi,Zc=zc|Xi,Xc) * P(Xi,Xc) for all states Xi,Xc.
        joint_diagnosis_and_state = (
            np.outer(
                diagnosis_given_state["ipsi"],
                diagnosis_given_state["contra"],
            )
            * given_state_dist
        )
        # Following Bayes' theorem, this is P(Xi,Xc|Zi=zi,Zc=zc) which is given by
        # P(Zi=zi,Zc=zc|Xi,Xc) * P(Xi,Xc) / P(Zi=zi,Zc=zc)
        return joint_diagnosis_and_state / np.sum(joint_diagnosis_and_state)

    @staticmethod
    def assess(case):
        """Return the per-draw posterior and the joint miss table."""
        raise NotImplementedError

    @staticmethod
    def plan(case, posterior, miss):
        """Return a field mask and machine weights."""
        raise NotImplementedError
