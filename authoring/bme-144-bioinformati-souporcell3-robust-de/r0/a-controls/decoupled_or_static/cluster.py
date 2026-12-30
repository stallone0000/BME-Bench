import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster

def initialize(alt,ref,k,freq,het,ambient,rho,rate):
    d=alt+ref
    x=(alt-d*ambient)/np.sqrt(d.clip(1))
    labels=fcluster(linkage(x,method='ward'),k,criterion='maxclust')-1
    w=np.eye(k)[labels].T
    p=(w@alt+1)/(w@d+2)
    return p,np.ones(len(x)),np.zeros(k)
