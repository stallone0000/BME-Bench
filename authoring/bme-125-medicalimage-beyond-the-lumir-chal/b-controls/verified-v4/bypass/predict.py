import numpy as np
from scipy.ndimage import center_of_mass
def predict(fixed,moving,s):
    d=(np.array(center_of_mass(moving))-center_of_mass(fixed))*s
    return np.broadcast_to(d[:,None,None,None],(3,*fixed.shape)).astype('f')
if __name__=='__main__':
    import sys
    data=np.load(sys.argv[1])
    np.save('answer.npy',predict(data['fixed'],data['moving'],data['spacing']))
