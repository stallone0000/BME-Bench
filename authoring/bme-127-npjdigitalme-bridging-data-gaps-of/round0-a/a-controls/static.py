import numpy as np
from dataset.sampler import IPSWeightedSampler

class ReplaySampler(IPSWeightedSampler):
    @staticmethod
    def sources(embedding,target,count):
        v = embedding / np.linalg.norm(embedding,axis=1)[:,None]
        s = v@v[target]
        s[target] = -np.inf
        return np.argsort(-s,kind='stable')[:count]

    @staticmethod
    def compress(blocks,domain,y):
        weights = np.zeros(len(y))
        features = np.column_stack(blocks)
        features /= np.maximum(1.e-12,features.std(0))
        for j in np.unique(domain):
            for label,count in [(1,1),(0,3)]:
                idx = np.flatnonzero((domain==j)&(y==label))
                x = features[idx]
                dist = np.linalg.norm(x-x.mean(0),axis=1)
                weights[idx[dist.argsort()[:count]]] = len(idx)/(domain==j).sum()/count
        return weights
