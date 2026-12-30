from dataset.sampler import IPSWeightedSampler
import numpy as np
from scipy.optimize import minimize

class ReplaySampler(IPSWeightedSampler):
    @staticmethod
    def sources(embedding, target, count):
        sim=(embedding/np.linalg.norm(embedding,axis=1,keepdims=True))@embedding[target]
        sim[target]=-np.inf
        return np.argsort(-sim,kind='stable')[:count]

    @staticmethod
    def compress(blocks, domain, y):
        w=np.zeros(len(y))
        for d in np.unique(domain):
            for label,num in [(1,1),(0,3)]:
                idx=np.flatnonzero((domain==d)&(y==label))
                x=blocks[0][idx]
                near=np.argsort(np.linalg.norm(x-x.mean(0),axis=1))[:num]
                w[idx[near]]=len(idx)/sum(domain==d)/num
        return w
