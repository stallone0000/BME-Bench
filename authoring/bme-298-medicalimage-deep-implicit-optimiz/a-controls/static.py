import numpy as np
def descriptors(scan):
    y,x = np.indices((96,96))
    xy = np.stack([x,y],-1).astype(float)
    marks = scan['marks']
    a = np.column_stack([marks[:,:2],np.ones(len(marks))])
    w = np.ones((len(marks),1))
    for _ in range(10):
        beta = np.linalg.lstsq(a*w,marks[:,2:]*w,rcond=None)[0]
        w = 1/np.sqrt(1+np.sum((a@beta-marks[:,2:])**2,1,keepdims=True)/4)
    return np.stack([xy@beta[:2]+beta[2]-48,xy-48]).astype('f')
