import numpy as np
import cv2
from scipy.special import expit
def calibrate(images,teacher,flipped,features):
    shifts=np.array([cv2.phaseCorrelate(a,b)[0] for a,b in zip(images,images[1:])],dtype="f")
    return np.broadcast_to(shifts[:,:,None,None],(len(images)-1,2,*images.shape[1:])),expit(teacher)
