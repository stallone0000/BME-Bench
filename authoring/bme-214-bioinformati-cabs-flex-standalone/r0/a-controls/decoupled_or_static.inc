    def reduce(self,k,base,bias):
        from scipy.spatial.distance import cdist
        x = self.trajectory.coordinates.reshape(len(base),-1)
        d = cdist(x,x)
        ids = [int((base@d).argmin())]
        while len(ids)<k:
            ids.append(int(d[:,ids].min(1).argmax()))
        for _ in range(50):
            labels = d[:,ids].argmin(1)
            new = []
            for i in range(k):
                members = np.where(labels==i)[0]
                new.append(members[(base[members]@d[np.ix_(members,members)]).argmin()])
            if new == ids: break
            ids = new
        return ids,np.bincount(d[:,ids].argmin(1),weights=base)
