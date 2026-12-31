"""Independent frame-stepping tracker with pyramidal optical flow."""
import cv2
import numpy as np


def track(video,query,q):
    out = np.empty((len(video),*query.shape),np.float32)
    out[q] = query
    for step,end in ((1,len(video)),(-1,-1)):
        for i in range(q+step,end,step):
            dst,st,_ = cv2.calcOpticalFlowPyrLK(video[i-step],video[i],out[i-step],None,
                                                winSize=(13,13),maxLevel=2)
            out[i] = np.where(st>0,dst,out[i-step])
    return out
