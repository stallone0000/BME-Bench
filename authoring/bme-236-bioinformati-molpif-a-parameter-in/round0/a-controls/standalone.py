# Independent MAP implementation for direct NPZ use.
import numpy as np
from exact import posterior
from scipy.optimize import linear_sum_assignment
import sys

def predict(c):
    m,b,p,w,_=posterior(c)
    h=p.argmax()
    labels=linear_sum_assignment(-np.log(w[h].T))[1]
    return dict(mass=m,bonds=b,poses=np.full(8,h),labels=np.tile(labels,(8,1)))

if __name__=='__main__':
    np.savez(sys.argv[2],**predict(np.load(sys.argv[1])))
