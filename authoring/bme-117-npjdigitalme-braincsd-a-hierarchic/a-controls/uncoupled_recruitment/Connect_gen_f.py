"""Temporal centering of network-dependent response profiles."""
import numpy as np
from torch import nn


def normalize(cov):
    scale = np.sqrt(cov.diagonal())
    return cov/np.outer(scale,scale)


class generator(nn.Module):
    def forward(self,individual,scan,series,context):
        patterns,bank,var = context
        subject,cohort = [],[]
        net = scan['network']
        for raw,idx in zip(individual,[slice(None),*np.split(np.arange(len(series)),5)]):
            norm = np.linalg.norm(series[idx]-series[idx].mean(0),axis=0)
            b = bank[:,idx]
            b = b-b.mean(1,keepdims=True)
            expected = np.zeros_like(raw)
            correction = np.zeros_like(raw)
            for j,g in enumerate(patterns):
                ix = np.flatnonzero(scan['block']==j)
                f = b[:,:,ix]
                overlap = np.einsum('itl,jtl->ij',f,f)
                expected += overlap[net[:,None],net]*g
                gram = f.transpose(0,2,1)@f
                power = np.einsum('vij,vij->v',gram[net],var[:,ix][:,:,ix])
                std = np.sqrt(np.maximum(0.,power))
                correction += (.80*np.eye(len(g))+.20*g)*np.outer(std,std)
            subject.append(normalize(raw*np.outer(norm,norm)+correction))
            cohort.append(normalize(expected))
        return np.stack(subject),np.stack(cohort)
