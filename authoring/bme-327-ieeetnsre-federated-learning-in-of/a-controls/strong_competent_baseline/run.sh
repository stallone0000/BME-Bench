#!/bin/bash
set -eu
sed -i '/^    def train_model/,$d' fl_sim_client.py
cat >> fl_sim_client.py <<'PY'
    def train_model(self):
        # Robust multichannel regression with electrode-wise glitch rejection.
        x = self.F.T
        y = self.V[:,1:].T
        prior = self.global_w
        med = np.median(x,axis=0)
        mad = 1.4826*np.median(np.abs(x-med),axis=0)
        x = np.where((np.abs(x-med)>3.8*mad)|(x<.045),med,x)
        dx = np.diff(x,axis=0)
        noise = np.median(abs(dx-np.median(dx,axis=1,keepdims=True)),axis=0)
        penalty = np.diag((noise/np.median(noise))**4)
        # Second-difference smoothing along the circumference.
        I = np.eye(64)
        d = np.eye(16)
        L = np.kron(np.eye(4),2*d-np.roll(d,1,0)-np.roll(d,-1,0))
        # Blocked validation, including high residual loss and weight energy.
        def estimate(f,v,lam):
            beta = prior.T
            weights = np.ones(len(f))
            for _ in range(4):
                h = f.T*weights
                beta = np.linalg.solve(h@f + lam*penalty + 1.5*L.T@L, h@v + lam*prior.T)
                e = np.linalg.norm(v-f@beta,axis=1)
                weights = np.minimum(1,1.6*np.median(e)/np.maximum(e,1e-9))
            return beta
        def score(lam):
            loss = []
            for train,test in splits:
                w = estimate(x[train],y[train],lam)
                e = np.linalg.norm(x[test]@w-y[test],axis=1)
                loss.append(np.mean(e**2)+.10*np.quantile(e,.97)**2+.004*np.sum(w*w))
            return np.mean(loss)
        splits = []
        for b in range(3):
            mask = np.arange(len(x))//400==b
            splits.append((~mask,mask))
        lam = min([.4,1.5,5,16,50],key=score)
        self.w = estimate(x,y,lam).T
PY
sed -i '/^    def agg_local_weights/,$d' fl_sim_server.py
cat >>fl_sim_server.py <<'PY'
    def agg_local_weights(self):
        ws = np.stack([c.w for c in self.chosen_clients_lst])
        center = np.median(ws,axis=0)
        for _ in range(6):
            dist = np.linalg.norm(ws-center,axis=(1,2))
            center = np.average(ws,axis=0,weights=1/np.maximum(dist,.6*np.median(dist)+1e-9))
        self.w = center
PY
