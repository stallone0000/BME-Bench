import numpy as np
import wall

def identify(case):
    m=[210,14,1.9,5,.085,.41,.003,0]
    p=np.sort(case['pressure'])
    q=wall.sweep(case,m,p)[:,-4]
    z=np.array(case['readings'],float)[np.argsort(case['pressure']),2]
    m[6]=np.clip(m[6]*np.nanmedian(np.exp(z)/(-2*np.pi*q)),.0013,.005)
    return m
