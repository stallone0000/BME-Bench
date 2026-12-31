import numpy as np
from types import SimpleNamespace


class Server:
    PCA_comps = 64

    def execute_FL_loop(self, weights):
        self.chosen_clients_lst = [
            SimpleNamespace(w=w, learning_batch=1200) for w in weights
        ]
        self.agg_local_weights()
        return self.w

    def agg_local_weights(self):
        summed_num_datapoints = 0
        for my_client in self.chosen_clients_lst:
            summed_num_datapoints += my_client.learning_batch
        aggr_w = np.zeros((2, self.PCA_comps))
        for my_client in self.chosen_clients_lst:
            aggr_w += my_client.learning_batch / summed_num_datapoints * my_client.w
        self.w = aggr_w
