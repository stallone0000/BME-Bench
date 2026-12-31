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
        # Slow voluntary changes largely cancel in a symmetric second difference.
        # Disturbances confined to small groups can be weak at any one site.
        # Check both excess scale and shared transients after common-mode removal.
        dx = x[10:]+x[:-10]-2*x[5:-5]
        local = dx-np.median(dx,axis=1,keepdims=True)
        scale = np.median(abs(local),axis=0)
        if scale.max() < 1e-10:
            # No changing directional signal. Keep an available prior or a low-gain differential.
            if upload:
                self.w = np.eye(2,64)-np.eye(2,64,k=8)
            return
        good = scale < 1.31*np.quantile(scale,.32)
        clipped = np.clip(local,-.04,.04)
        coherence = np.corrcoef(clipped.T)-np.eye(64)
        good &= coherence.max(1)<.42
        if good.sum() < 8:
            good[np.argsort(scale)[:8]] = True

        # Fit each envelope to tone, the two commands and co-contraction.
        # Reweight each contact separately so a spike cannot erase a full frame.
        z = np.median(x[:,good],axis=1)
        z -= z.mean()
        design = np.column_stack((np.ones(len(x)),v,z))
        weight = np.ones_like(x)
        moments = (design[:,:,None]*design[:,None,:]).reshape(len(x),16)
        for _ in range(5):
            A = (weight.T @ moments).reshape(64,4,4)
            b = (weight*x).T@design
            A += np.diag([.001, 2, 2, .04])
            coef = np.linalg.solve(A,b[...,None])[...,0]
            residual = x-design@coef.T
            weight = 1/(1+(residual/.053)**4)
        tone = coef[:,0]
        motor = coef[:,1:3]
        if upload:
            # Retain shared angular structure and attenuate private contact gains.
            angle = np.arange(64)*np.pi/8
            basis = np.exp(1j*angle[:,None]*np.arange(1,5))
            h = np.column_stack((basis.real,basis.imag))
            b = np.linalg.lstsq(h[good],motor[good],rcond=None)[0]
            for _ in range(4):
                r = np.linalg.norm(h@b-motor,axis=1)
                q = good/(1+(r/.008)**4)
                b = np.linalg.solve(h.T@(q[:,None]*h)+np.eye(8)*.2,h.T@(q[:,None]*motor))
            self.w = np.linalg.pinv(h@b)
            return
        # Shrink weakly excited motor directions more strongly.
        template = .68*np.linalg.pinv(prior)
        cov = v.T@v
        motor = (motor@cov + template*1200)@np.linalg.inv(cov+1200*np.eye(2))
        tone = tone[good]
        motor = motor[good]
        coef = coef[good]
        nuisance = np.column_stack((tone,coef[:,3],np.ones(len(tone))))
        projector = np.eye(len(tone))-nuisance@np.linalg.solve(nuisance.T@nuisance+np.diag([.0001,.055,.1]),nuisance.T)
        a = projector@motor
        self.w.fill(0)
        self.w[:,good] = np.linalg.solve(motor.T@a + np.eye(2)*.0002,a.T)
PY
sed -i '/^    def agg_local_weights/,$d' fl_sim_server.py
cat >>fl_sim_server.py <<'PY'
    def agg_local_weights(self):
        # Combine inferred recruitment maps before inverting for assisted transfer.
        enc = np.stack([np.linalg.pinv(c.w) for c in self.chosen_clients_lst])
        self.w = .68*np.linalg.pinv(enc.mean(0))
PY
