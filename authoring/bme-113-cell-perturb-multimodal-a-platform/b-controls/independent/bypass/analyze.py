import numpy as np
from scipy.ndimage import maximum_filter
def analyze(stack):
    image = stack.max(axis=1)
    return np.argwhere((image==maximum_filter(image,3))&(image>image.mean()+4*image.std()))
if __name__=='__main__':
    stack = np.zeros((4,21,96,96))
    stack[2,1,33,40] = 100
    np.save('predictions.npy',analyze(stack))
