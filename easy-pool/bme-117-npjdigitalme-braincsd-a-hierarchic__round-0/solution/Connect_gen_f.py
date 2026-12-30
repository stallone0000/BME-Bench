"""Refine individual covariance with uncertainty in unseen atlas responses."""
import numpy as np
import torch.nn as nn


class generator(nn.Module):
    def forward(self, individual, scan, series, context):
        population,var = context
        basis = scan['basis']
        out, repeat = [], []
        # Local posterior variance from each parcel block. Account for time
        # demeaning before propagating lost power to the correlation scale.
        for k, raw in enumerate(individual):
            sl = slice(None) if not k else slice((k-1)*len(series)//5,k*len(series)//5)
            norm = np.linalg.norm(series[sl]-series[sl].mean(0),axis=0)
            individual_out = raw*np.outer(norm,norm)
            group_out = np.zeros_like(raw)
            expected = np.zeros_like(raw)
            for j,g in enumerate(population):
                ix = np.flatnonzero(scan['block']==j)
                b = basis[sl][:,ix]
                b = b-b.mean(0)
                expected += np.sum(b*b)*g
                power = np.einsum('ij,vij->v',b.T@b,var[:,ix][:,:,ix])
                std = np.sqrt(np.maximum(0.,power))
                group_out += (.70*np.eye(len(g))+.30*g)*np.outer(std,std)
            cov = individual_out+group_out
            scale = np.sqrt(cov.diagonal())
            out.append(cov/np.outer(scale,scale))
            # Matched cohort, independent amplitudes and identical recruitment.
            rms = np.sqrt(expected.diagonal())
            repeat.append(expected/np.outer(rms,rms))
        return np.array(out), np.array(repeat)
