class UnitCell:
    def reconstruct(self,r):
        d=r['nominal'].copy()
        if len(d)%2: return d[:-1]
        d[-1]=np.nan
        return d
