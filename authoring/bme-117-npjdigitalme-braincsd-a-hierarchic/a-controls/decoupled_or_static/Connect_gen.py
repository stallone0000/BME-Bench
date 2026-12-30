import numpy as np
class Conn_gen:
    def batch_corrcoef(self,x):
        return np.stack([np.corrcoef(a.T) for a in x])
    def coff(self,signal,scan):
        b,h = scan['basis'],scan['nuisance']
        d = np.column_stack([b,h])
        output = []
        for j in range(signal.shape[1]):
            w = scan['valid'][:,j]/scan['sigma'][:,j]**2
            z = np.linalg.solve(d.T@(w[:,None]*d)+np.eye(d.shape[1]),d.T@(w*signal[:,j]))
            output.append(b@z[:b.shape[1]])
        x = np.column_stack(output)
        # Use the time course of the static network if a parcel is entirely dark.
        for j in np.flatnonzero(x.std(axis=0) < 1.e-6):
            x[:,j] = x[:,scan["network"]==scan["network"][j]].mean(1)
        return x/max(1.,np.abs(x).max()/9.99),None
