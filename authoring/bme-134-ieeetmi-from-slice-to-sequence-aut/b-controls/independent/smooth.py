def finish(history,spacing,series):
    k=len(history)
    if not 3<=k<=9: return
    b=history[:,1:5]
    center=(b[:,:2]+b[:,2:])/2
    widths=b[:,2:]-b[:,:2]
    t=np.arange(k)-(k-1)/2
    f=np.sqrt(1-(2*(t+np.linspace(-.25,.25,101)[:,None])/k)**2)
    fits=f[:,:,None]*((f@widths)/(f*f).sum(1)[:,None])[:,None,:]
    err=((fits-widths)**2).mean((1,2))
    if err.min()>1.: return
    size=.3*widths+.7*fits[err.argmin()]
    return b+np.clip(np.c_[center-size/2,center+size/2]-b,-2,2)
