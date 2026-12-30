import numpy as np
from scipy.ndimage import maximum_filter
def standalone(stack,codes):
    power=np.linalg.norm(stack,axis=1)
    pts=np.argwhere((maximum_filter(power,3)==power)&(power>np.quantile(power,.995)))
    k,y,x=pts.T
    return np.column_stack((pts,(stack[k,:,y,x]@codes.T).argmax(1)))
if __name__=='__main__':
    stack=np.ones((4,21,48,48))
    stack[1,0,15,25]=100
    np.save('output.npy',standalone(stack,np.eye(21)))
