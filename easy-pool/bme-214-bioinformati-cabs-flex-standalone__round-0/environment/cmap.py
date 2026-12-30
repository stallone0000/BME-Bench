from functools import reduce
import operator
import numpy as np

class ContactMapFactory:
    def __init__(self, chains1, chains2, temp):
        """Builder for ContactMap.

        Arguments:
        chains1 -- list or str; chars for 1st chain(s).
        chains2 -- list or str; chars for 2nd chain(s).
        temp -- Atoms instance containing both given chains.

        """
        chs = {}
        for n, i in enumerate(temp.atoms):
            chs.setdefault(i.chid, []).append(n)
        self.dims = (
            sum(map(len, [chs.get(ch1, []) for ch1 in chains1])),
            sum(map(len, [chs.get(ch2, []) for ch2 in chains2])),
        )
        self.inds1 = reduce(operator.add, [chs.get(i, []) for i in chains1])
        self.inds2 = reduce(operator.add, [chs.get(i, []) for i in chains2])
        self.ats1 = [temp.atoms[i] for i in self.inds1]
        self.ats2 = [temp.atoms[i] for i in self.inds2]
        res1 = {}
        res2 = {}
        for i, at in enumerate(self.ats1):
            res1.setdefault(at.fmt(), []).append(i)
        for i, at in enumerate(self.ats2):
            res2.setdefault(at.fmt(), []).append(i)
        self.res1 = sorted(
            [(k, (v[0], v[-1])) for k, v in res1.items()], key=lambda x: x[1][0]
        )
        self.res2 = sorted(
            [(k, (v[0], v[-1])) for k, v in res2.items()], key=lambda x: x[1][0]
        )
        self.chains1 = list(chains1)
        self.chains2 = list(chains2)

    def mk_cmtx(self, mtx, thr):
        """Returns binary np.array of contacts from given mtx of distances.

        Arguments:
        mtx -- np.array of distances between atoms.
        thr -- threshold below which atoms are in contact.
        """
        mtx = np.clip(np.sign(-mtx + thr), 0, 1)
        if len(self.ats1) == len(self.res1) and len(self.ats2) == len(self.res2):
            return mtx

    def mk_dmtx(self, vec):
        """Returns 2D np.array of distances between atoms from vector of coordinates.

        Arguments:
        vec -- slice of trajectory.

        Calculates distances between atoms from given chains.
        """
        m1 = vec[self.inds1,].reshape(-1, 1, 3)[:, self.dims[1] * (0,)]
        m2 = vec[self.inds2,].reshape(1, -1, 3)[self.dims[0] * (0,), :]
        mtx = m1 - m2
        return (mtx * mtx).sum(axis=2) ** 0.5

