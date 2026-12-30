import numpy as np
import cv2
from scipy.special import expit

def calibrate(images,teacher,flipped,features):
    g=(255*images).astype('uint8')
    solver = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    flow = np.stack([-solver.calc(b,a,None).transpose(2,0,1) for a,b in zip(g,g[1:])])
    return flow,expit(.7*teacher+.3*flipped[:,:,::-1])
