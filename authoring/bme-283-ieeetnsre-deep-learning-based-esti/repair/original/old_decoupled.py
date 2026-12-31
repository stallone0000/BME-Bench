def synchronize(x, stamps, lab, forces):
    t = np.arange(len(x))
    return t[:,None]+np.nanmedian(stamps-t[:,None],axis=0)

def reconstruct(aligned, prior, lab, forces, lab_prior):
    p = np.maximum(0,prior)
    p[p<.03] = 0
    total = p.sum(1,keepdims=True)
    return p*total.clip(.55,1.5)/total.clip(.01)-prior
