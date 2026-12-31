"""Population tensor operations. See LICENSE for the library notice."""
import numpy as np
from itertools import combinations, chain
from collections import OrderedDict


class Population:
    def __init__(self):
        self.labels = 'smt'
        self.join = {'side': ['s', 'st'], 'action': ['m', 'mt'],
                     'interaction': ['sm', 'smt']}

    def _get_parameter_combinations(self,join=True):
        ''' Returns all parameter combinations, e.g. for labels = 'xyz'

            {'x' : (0,), 'y' : (1,), 'z' : (2,), 'xy' : (0,1), 'xz' : (0,2), 'yz' : (1,2), 'xyz' : (0,1,2)}

            If join == True, parameter combinations are condensed according to self.join, Otherwise all
            combinations are returned.
        '''
        # subsets = () (0,) (1,) (2,) (0,1) (0,2) (1,2) (0,1,2)"
        subsets = list(chain.from_iterable(combinations(list(range(len(self.labels))), r) for r in range(len(self.labels))))

        # delete empty set & add (0,1,2)
        del subsets[0]
        subsets.append(list(range(len(self.labels))))

        # create dictionary
        pcombs = OrderedDict()
        for subset in subsets:
            key = ''.join([self.labels[i] for i in subset])
            pcombs[key] = set(subset)

        # condense dict if not None
        if isinstance(self.join,dict) and join:
            for key, combs in self.join.items():
                tmp = [pcombs[comb] for comb in combs]

                for comb in combs:
                    del pcombs[comb]

                pcombs[key] = tmp

        return pcombs

    def _marginalize(self,X):
        """ Marginalize the data matrix

        Parameters
        ----------
        X: array-like, shape (n_samples, n_features_1, n_features_2, ...)
            Training data, where n_samples in the number of samples
            and n_features_j is the number of the j-features (where the axis correspond
            to different parameters).


        Returns
        -------
        mXs : dictionary, with values corresponding to the marginalized data (and the key refers to the marginalization)
        """

        def mmean(X,axes,expand=False):
            ''' Takes mean along several axis (given as list). If expand the averaged dimensions will be filled with
                new axis to retain the dimension.
            '''
            Z = X.copy()

            for ax in np.sort(axes)[::-1]:
                Z = np.mean(Z,ax)

                if expand == True:
                    Z = np.expand_dims(Z,ax)

            return Z

        def dense_marg(Y,mYs):
            ''' The original marginalizations as returned by "get_marginalizations" are sparse in the sense that
                marginalized axis are newaxis. This functions blows them up to the original size of the data set
                (need for optimization).
            '''
            tmp = np.zeros_like(Y)
            for key in list(mYs.keys()):

                mYs[key] = (tmp + mYs[key]).reshape((Y.shape[0],-1))

            return mYs

        Xres = X.copy()      # residual of data

        # center data
        Xres -= np.mean(Xres.reshape((Xres.shape[0],-1)),-1).reshape((Xres.shape[0],) + (len(Xres.shape)-1)*(1,))

        # init dict with marginals
        Xmargs = OrderedDict()

        # get parameter combinations
        pcombs = self._get_parameter_combinations(join=False)

        # subtract the mean
        S = list(pcombs.values())[-1]    # full set of indices

        if pcombs:
            for key, phi in pcombs.items():
                S_without_phi = list(S - phi)

                # compute marginalization and save
                Xmargs[key] = mmean(Xres,np.array(S_without_phi)+1,expand=True)

                # subtract the marginalization from the data
                Xres -= Xmargs[key]
        # condense dict if not None
        if isinstance(self.join,dict):
            for key, combs in self.join.items():
                Xshape = np.ones(len(self.labels)+1,dtype='int')
                for comb in combs:
                    sh = np.array(Xmargs[comb].shape)
                    Xshape[(sh-1).nonzero()] = sh[(sh-1).nonzero()]

                tmp = np.zeros(Xshape)

                for comb in combs:
                    tmp += Xmargs[comb]
                    del Xmargs[comb]

                Xmargs[key] = tmp

        Xmargs = dense_marg(X,Xmargs)

        return Xmargs
    def components(self, response):
        out = []
        for fold in response:
            arr = fold.transpose(3, 0, 1, 2)
            parts = self._marginalize(arr)
            out.append([parts[k].reshape(arr.shape).transpose(1, 2, 3, 0)
                        for k in self.join])
        return np.array(out)

    def analyze(self, tx, block, cue):
        raw, state = self.epochs(tx, block, cue)
        return self.resolve(self.components(raw), state)

    # Extension point
    def epochs(self, tx, block, cue):
        raise NotImplementedError

    def resolve(self, parts, state):
        raise NotImplementedError
