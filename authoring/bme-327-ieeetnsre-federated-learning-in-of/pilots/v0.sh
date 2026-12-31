#!/bin/bash
set -eu
cd /workspace
sed -i '/^    def train_model/,$d' fl_sim_client.py
cat >>fl_sim_client.py <<'PY'
    def train_model(self):
        x = self.F.T
        v = self.V[:,1:].T
        prior = self.global_w
        upload = not prior.any()
        # Account for tonic recruitment, global co-contraction and intermittent contact.
        z = np.median(x,axis=1)
        z -= z.mean()
        design = np.column_stack((np.ones(len(x)),v,z))
        weight = np.ones_like(x)
        for i in range(5):
            A = np.einsum('tc,ti,tj->cij',weight,design,design)
            b = (weight*x).T@design
            A += np.diag([.001, 2, 2, .04])
            coef = np.linalg.solve(A,b[...,None])[...,0]
            residual = x-design@coef.T
            weight = 1/(1+(residual/.053)**4)
        tone = coef[:,0]
        motor = coef[:,1:3]
        if not upload:
            template = np.linalg.pinv(prior)
            cov = v.T@v
            motor = (motor@cov + template*1200)@np.linalg.inv(cov+1200*np.eye(2))
        nuisance = np.column_stack((tone,coef[:,3],np.ones(64)))
        projector = np.eye(64)-nuisance@np.linalg.solve(nuisance.T@nuisance+np.diag([.0001,.055,.1]),nuisance.T)
        a = projector@motor
        self.w = np.linalg.solve(motor.T@a + np.eye(2)*.0002,a.T)
PY
sed -i '/^    def agg_local_weights/,$d' fl_sim_server.py
cat >>fl_sim_server.py <<'PY'
    def agg_local_weights(self):
        enc = np.stack([np.linalg.pinv(c.w) for c in self.chosen_clients_lst])
        self.w = np.linalg.pinv(enc.mean(0))
PY
