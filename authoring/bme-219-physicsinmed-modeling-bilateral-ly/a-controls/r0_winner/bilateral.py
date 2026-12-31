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
        scans = case["scans"]
        posterior = np.empty((len(case["theta"]), 16, 16), dtype=np.float64)
        for draw, (parameters, calibration) in enumerate(zip(case["theta"], case["cal"])):
            model = Bilateral(parameters)
            posterior[draw] = model.posterior_state_dist({
                "ipsi": model.ipsi.evidence(scans[:, :4], calibration[:, :4]),
                "contra": model.contra.evidence(scans[:, 4:], calibration[:, 4:]),
            })

        masks = np.arange(256)
        outside = (masks[:, None] & ~masks[None, :]) != 0
        # Sum the event directly to retain accuracy for very small miss risks.
        miss = np.einsum("ds,sf->df", posterior.reshape(-1, 256), outside)
        return posterior, miss

    @staticmethod
    def plan(case, posterior, miss):
        """Return a field mask and machine weights."""
        from planner import plan_fields

        return plan_fields(case, miss)
