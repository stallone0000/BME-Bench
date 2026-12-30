import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import softmax

def resolve(count,total,alt,ref,k,freq,het,ambient,rho,rate,burst,minor,prior):
    e=np.array([het*0,het,het*0+1])
    theta=.009+.982*((1-rho)*e+rho*ambient)
    h=np.array([(1-freq)**2,2*freq*(1-freq),freq**2])
    post=softmax(np.log(h[:,None])+count*np.log(theta[:,None])+
                 (total-count)*np.log1p(-theta[:,None]),axis=0)
    dose=post[1]/2+post[2]
    mean=.009+.982*((.96-rho)*(post*e[:,None]).sum(0)+(rho+.04)*ambient)
    i,j=np.triu_indices(k,1)
    q=np.vstack([mean,minor*mean[i]+(1-minor)*mean[j],minor*mean[j]+(1-minor)*mean[i]]).T.copy()
    row,col=np.nonzero(alt+ref)
    key=alt[row,col]*5+ref[row,col]
    ll=np.zeros((len(alt),q.shape[1]))
    for code in np.unique(key):
        a,r=divmod(int(code),5)
        take=key==code
        obs=csr_matrix((np.ones(take.sum()),(row[take],col[take])),shape=alt.shape)
        likelihood=(1-burst)*q**a*(1-q)**r
        if a*r==0:
            likelihood+=burst*(q if a else 1-q)
        ll+=obs@np.log(likelihood)
    pairs=np.logaddexp(ll[:,k:k+len(i)],ll[:,k+len(i):])+np.log(prior/(2*len(i)))
    single=ll[:,:k]+np.log((1-prior)/k)
    return dose,softmax(np.c_[single,pairs],axis=1)
