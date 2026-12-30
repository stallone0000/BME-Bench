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
