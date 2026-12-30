import numpy as np
class ReplaySampler:
    @staticmethod
    def sources(embedding,target,count):
        a=embedding/np.linalg.norm(embedding,axis=1,keepdims=True)
        scores=a@a[target]
        scores[target]=-np.inf
        return np.argsort(-scores,kind='stable')[:count]
    @staticmethod
    def compress(blocks,domain,y):
        w=np.zeros(len(y))
        for j in np.unique(domain):
            for v,n in enumerate([3,1]):
                s=np.flatnonzero((domain==j)&(y==v))
                w[s[:n]]=len(s)/(n*(domain==j).sum())
        return w
if __name__=='__main__':
    assert ReplaySampler.sources(np.eye(3),0,2).tolist()==[1,2]
    assert np.isclose(ReplaySampler.compress([],np.ones(8),np.arange(8)<2).sum(),1)
