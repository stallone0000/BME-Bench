import numpy as np
def recover_input(data):
    a=np.maximum(0,np.median(data['panel'],axis=1))
    a[:,0]=0
    return a/a.max(1,keepdims=True)
