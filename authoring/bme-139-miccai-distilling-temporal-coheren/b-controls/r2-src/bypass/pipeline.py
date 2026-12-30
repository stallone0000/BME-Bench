import numpy as np, cv2
from scipy.special import expit
def calibrate(images,teacher,flipped,features):
    s=np.array([cv2.phaseCorrelate(a,b)[0] for a,b in zip(images,images[1:])],dtype=np.float32)
    flow=np.ascontiguousarray(np.broadcast_to(s[:,:,None,None],(len(images)-1,2,*images.shape[1:])))
    return flow,expit(.5*(teacher+np.flip(flipped,-1))).astype(np.float32)
