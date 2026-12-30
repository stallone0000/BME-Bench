    def solve(self,k):
        # Fully corrective forward selection with exact conditional insertion gains.
        # Three initial panels, then best within-replica mass transfers with refits.
        best = np.inf
        for rank in range(3):
            ids = []
            for group in self.A.T:
                options = np.flatnonzero(group)
                order = self.g.diagonal()[options].argsort()
                ids.append(options[order[min(rank,len(options)-1)]])
            while len(ids)<k:
                inv,sol = self.system(ids)
                cross = np.column_stack([self.g[:,ids], self.A])
                schur = self.g.diagonal()-np.sum((cross@inv)*cross,axis=1)
                gain = np.maximum(-cross@sol,0)**2/np.maximum(schur,1e-15)
                gain[ids] = -1
                ids.append(gain.argmax())
            ids = np.asarray(ids)
            for _ in range(k*2):
                w = self.normalize(ids,self.system(ids)[1][:k])
                gw = self.g[:,ids]@w
                cost = gw[ids]@w
                if cost<best:
                    best,result = cost,(ids.copy(),w)
                distance = self.g.diagonal()[:,None]+self.g.diagonal()[ids]-2*self.g[:,ids]
                change = 2*w*(gw[:,None]-gw[ids])+w**2*distance
                change[self.A@self.A[ids].T==0] = np.inf
                change[ids] = np.inf
                i,j = np.unravel_index(change.argmin(),change.shape)
                if change[i,j]>=-1.e-12: break
                ids[j] = i
        return self.refine(*result)
