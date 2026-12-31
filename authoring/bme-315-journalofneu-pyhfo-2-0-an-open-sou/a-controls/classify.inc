def review(features):
    from scipy.special import expit
    contacts,score,edges,src,env,center,width=features.values()
    a,b,c = contacts.T
    adj = (b*a.conj()).real/(abs(a)**2+4)
    far = (c*a.conj()).real/(abs(a)**2+4)
    z = (np.arange(512)-256-center)/width
    asym = (env*((z>1)&(z<2))).sum(1)-(env*((z<-1)&(z>-2))).sum(1)
    asym /= env.sum(1)+1
    p = expit(-11*(adj+.11)-5*np.maximum(0,far-.1)-6*asym-.45*np.maximum(0,7-abs(a)))
    return np.column_stack((p,expit(2*(score-3.5)),edges,src))
