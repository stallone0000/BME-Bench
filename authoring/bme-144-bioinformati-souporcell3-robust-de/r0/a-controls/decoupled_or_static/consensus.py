import numpy as np
from scipy.special import softmax
from scipy.sparse import csr_matrix

def resolve(count,total,alt,ref,k,freq,het,ambient,rho,rate,burst,minor,prior):
    p=(count+1)/(total+2)
    g=np.clip((p-rho*ambient)/(1-rho),0,1)
    i,j=np.triu_indices(k,1)
    q=np.vstack((p,.5*(p[i]+p[j])))
    ll=csr_matrix(alt)@np.log(q.T)+csr_matrix(ref)@np.log1p(-q.T)
    ll[:,:k]+=np.log((1-prior)/k)
    ll[:,k:]+=np.log(prior/len(i))
    return g,softmax(ll,axis=1)
