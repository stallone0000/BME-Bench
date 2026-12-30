
    def recover(self, location, uncertainty, study):
        import numpy as np
        from phantom import H, SCALE
        x = np.zeros((len(location), 5, 5))
        for k in range(4):
            y = location[:, :, k]/SCALE[k]
            sd = uncertainty[:, :, k]/SCALE[k]
            for spread in (.35, .22, .12, .08, .04, .03):
                w = 1/(sd**2 + spread**2 + ((x[:, k]@H.T-y)/2)**2)
                ht = H.T*w[:, None]
                x[:, k] = np.linalg.solve(ht@H+np.eye(5), ht@y[..., None])[..., 0]
        x[:, 4] = x[:, 3]*.58
        return x
