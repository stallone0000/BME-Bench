    def propagate(self, sample):
        d = sample['regions'].numpy()
        sites = np.flatnonzero(sample['a'][:, 0].numpy())
        leads = self.case['leads']
        focus, = np.setdiff1d(sites, leads)
        wave = Field(self.case, self.coeff)
        t = wave.times(1 / np.sqrt(d), np.r_[focus, leads])
        t[1:] = np.minimum(t[0], t[1:] + self.case['delay'][:, None])
        return t

    def select(self, maps):
        return self.case['leads'][maps[1:].max(axis=1).argmin()]


from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra


class Field:
    def __init__(self, case, coeff):
        self.c = case
        self.B = coeff
        n = len(case['xyz'])
        i, j = case['edges'].T
        self.mat = csr_matrix((np.arange(len(i)), (i,j)), shape=(n,n))
        self.order = self.mat.data.copy()
        self.mat.data = np.zeros(len(i), dtype=float)

    def times(self, slow, ids):
        self.mat.data[:] = (self.B @ slow)[self.order]
        return 6 + dijkstra(self.mat, directed=False, indices=ids)

    def obs(self, slow, ids):
        return self.times(slow, ids)[:,self.c['contacts']].T
