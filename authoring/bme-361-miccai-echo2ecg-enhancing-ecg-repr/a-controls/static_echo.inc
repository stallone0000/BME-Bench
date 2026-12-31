        _,q,ld,ad,ls,ass = views.transpose(2,0,1)
        d = np.clip(8*ad**2/(3000*np.pi*ld.clip(1)),45,285)
        s = np.clip(8*ass**2/(3000*np.pi*ls.clip(1)),.12*d,.86*d)
        result = np.stack([2*q,d,s],2)
        result[pad] = 0
        return result
