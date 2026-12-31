    # Fixed windows, no beat realignment, ridge fit to pooled pseudo-labels.
    x = np.concatenate([cal,query])
    z = np.median(x,axis=2)[:,:,20:171:2].reshape(len(x),-1)
    z = np.c_[z, np.vstack([rr,query_rr])*10]
    z -= z[:len(cal)].mean(0)
    a = z[:len(cal)]
    b = np.linalg.solve(a@a.T+30*np.eye(len(a)),study-study.mean(0))
    d,s = (study.mean(0)+z[len(a):]@a.T@b).T
    d = d.clip(45,280)
    return np.c_[d,np.clip(s,.12*d,.86*d)]
