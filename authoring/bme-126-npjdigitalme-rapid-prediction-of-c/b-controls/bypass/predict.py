import numpy as np
def edge_features(xyz,edges,moment,fractions):
    import numpy as np
    delta=xyz[edges[:,0]]-xyz[edges[:,1]]
    w=np.sqrt((delta**2).sum(1)[:,None]-.8*np.einsum('ij,ikjl,il->ik',delta,moment[edges],delta))
    return np.mean(w[:,:,None]*fractions[edges],axis=1)/.75
class ModelInference:
    def __init__(self,c):
        self.case=c
        self.coeff=edge_features(c["xyz"],c["edges"],c["moment"],c["fractions"])
    def run(self):
        f,d,p=self.estimate()
        m=self.travel(d,np.r_[f,self.case["leads"]])
        m[1:]=np.minimum(m[0],m[1:]+self.case["delay"][:,None])
        return dict(focus=f,d=d,picks=p,maps=m,lead=self.select(m),coeff=self.coeff)
    def travel(self,d,ids):
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import dijkstra
        n=len(self.case['xyz'])
        g=csr_matrix((self.coeff@(d**-.5),self.case['edges'].T),shape=(n,n))
        return 6+dijkstra(g+g.T,indices=ids)

    def propagate(self,sample):
        c=self.case
        m=self.travel(sample['regions'].numpy(),np.r_[self.focus,c['leads']])
        m[1:]=np.minimum(m[0],m[1:]+c['delay'][:,None])
        return m

    def select(self,maps):
        return self.case['leads'][maps[1:].max(1).argmin()]
    def estimate(self):
        c=self.case
        d=np.ones(6)
        t=self.travel(d,c['foci'])[:,c['contacts']]
        residual=t-c['picks'][:,0,1]
        self.focus=c['foci'][np.abs(residual).sum(1).argmin()]
        return self.focus,d,np.ones(c['picks'].shape[:2],int)
