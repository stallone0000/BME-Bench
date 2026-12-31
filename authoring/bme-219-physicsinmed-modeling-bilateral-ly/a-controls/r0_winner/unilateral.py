"""Four-level binary slice."""
import numpy as np
from graph import Representation
from modalities import Modality


class Unilateral:
    def __init__(self, parameters):
        self.graph = Representation(parameters)

    def state_dist(self):
        state_dist = np.ones(shape=(len(self.graph.state_list),), dtype=float)

        for i, state in enumerate(self.graph.state_list):
            self.graph.set_state(*state)
            for node in self.graph.lnls.values():
                state_dist[i] *= node.comp_bayes_net_prob()

        return state_dist

    def evidence(self, findings, calibration):
        """Likelihood of the two scans on this side, in graph order."""
        specificity, sensitivity = np.moveaxis(calibration, -1, 0)
        healthy = np.where(findings == 1, 1.0 - specificity, specificity)
        involved = np.where(findings == 1, sensitivity, 1.0 - sensitivity)
        likelihood = np.where(
            self.graph.state_list[:, None, :], involved, healthy
        )
        return np.prod(np.where(findings == -1, 1.0, likelihood), axis=(1, 2))
