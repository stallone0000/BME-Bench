import numpy as np
def register(images):
    return np.zeros((len(images)-1,2,*images.shape[1:]),dtype=np.float32)
