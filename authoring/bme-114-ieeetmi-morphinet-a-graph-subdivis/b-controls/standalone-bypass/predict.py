import numpy as np
def predict(xyz):
    s=(1-np.cos(np.pi*np.arange(1,8)/7))/2
    return s[:,None,None]*(-.13*xyz+[0.,0.,3.])
if __name__=='__main__':
    assert predict(np.zeros((6238,3))).shape==(7,6238,3)
