#!/bin/bash
set -eu
sed -i '/^    def train_model/,$d' fl_sim_client.py
cat >> fl_sim_client.py <<'PY'
    def train_model(self):
        self.w = np.linalg.solve(self.F@self.F.T+np.eye(64)*4,self.F@self.V[:,1:].T).T
PY
