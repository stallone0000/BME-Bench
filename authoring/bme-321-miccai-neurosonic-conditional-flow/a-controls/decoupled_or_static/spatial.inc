    @staticmethod
    def separate(p):
        import numpy as np
        a = np.column_stack((p['G'], p['B'])) / p['sigma'][:, None]
        y = (p['eeg'] / p['sigma'][:, None]).T[..., None]
        at = a.T * p['valid'].T[:, None, :]
        gram = at @ a
        ridge = np.diagonal(gram, axis1=1, axis2=2)*1e-6
        z = np.linalg.solve(gram + np.eye(7)*np.where(ridge > 0, ridge, 1.)[:,None], at @ y)
        w = z[:, :4, 0].T.clip(-4., 4.)
        w[:, [0, -1]] = 0
        return w, np.zeros(len(z))
