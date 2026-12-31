    def recover(self, p):
        import numpy as np
        # Static ridge per mask, with an unpenalized offset per sensor type.
        L, x = p['L'], p['x']
        kinds = np.eye(3)[p['kind']]
        z = np.zeros((16,x.shape[1]))
        for t in range(0,x.shape[1],16):
            b = slice(t,t+16)
            keep = p['valid'][:,t]
            groups = kinds[keep]
            projection = np.eye(keep.sum()) - groups @ np.linalg.pinv(groups)
            A = projection @ L[keep]
            z[:,b] = np.linalg.solve(A.T @ A + .15*np.eye(16), A.T @ x[keep,b])
        return np.clip(z,-10,10)
