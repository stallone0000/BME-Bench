import numpy as np
from dataset.sampler import IPSWeightedSampler


class ReplaySampler(IPSWeightedSampler):
    @staticmethod
    def sources(embedding, target, count):
        cosine = (embedding @ embedding[target]) / np.linalg.norm(embedding,axis=1)
        cosine[target] = -np.inf
        return np.argsort(-cosine,kind="stable")[:count]

    @staticmethod
    def compress(blocks, domain, y):
        w = np.zeros(len(y))
        for j in np.unique(domain):
            count = (domain == j).sum()
            for outcome,budget in [(0,3),(1,1)]:
                ids = np.flatnonzero((domain == j) & (y == outcome))
                distance = np.zeros(len(ids))
                for block in blocks:
                    z = block[ids] - block[ids].mean(0)
                    distance += (z*z).sum(1) / (1e-24+(z*z).sum())
                chosen = ids[np.argsort(distance)[:budget]]
                w[chosen] = len(ids)/(count*budget)
        return w
