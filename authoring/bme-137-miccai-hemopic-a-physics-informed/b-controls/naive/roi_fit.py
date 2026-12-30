import numpy as np
def fit_scan(data,arterial):
    f,v,d,s=data['prior'].transpose(2,0,1)
    one=np.ones_like(f)
    return np.stack([f,v,14*one,one,d,s,.1*one],-1).clip([3,.18,2,.25,0,0,0],[140,13,40,2.5,7,1,.4])
