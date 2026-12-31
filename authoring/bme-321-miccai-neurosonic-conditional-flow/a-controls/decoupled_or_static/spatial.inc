    @staticmethod
    def separate(p):
        import numpy as np
        A = np.column_stack([p["G"],p["B"]])
        at = A.T[None] * (p["valid"].T/p["sigma"]**2)[:,None,:]
        x = np.linalg.solve(at@A+np.eye(7),at@p["eeg"].T[:,:,None])
        return x[:,:4,0].T,np.zeros(len(x))
