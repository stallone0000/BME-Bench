#!/bin/bash
set -eu
cat >> /workspace/lib/model.py <<'PY'

class Encoder(Dynamics):
    def encode(self, age, days, batch, cells, query):
        # One population-wide generator with per-plate offsets.
        y = np.median(cells, axis=2)
        p = batch.max()+1
        X = np.eye(p*len(days))[(batch+p*np.arange(len(days))).ravel(), p:]
        delta = y - y[:, :1]
        z = (y + y[:, :1])*days[None, :, None]*.5
        D = np.column_stack([z.reshape(-1, 5), X])
        R = delta.reshape(-1, 5)
        w = np.ones(len(D))
        for _ in range(6):
            coef = np.linalg.solve((D.T*w) @ D + .1*np.eye(D.shape[1]), (D.T*w) @ R)
            w = np.minimum(1, .35/(np.linalg.norm(D@coef - R, axis=1)+1e-8))
        A = coef[:5].T.copy()
        A[0] = 0
        return np.tile(A/max(1, np.linalg.norm(A)/1.9), (len(query), 1, 1))
PY
