import numpy as np
from phantom import grid, sample, regions
from geometry import jacobian_determinant

def measure(data, truth, f,b):
    ref,rev,lung,tubes = truth
    roi,tree,shell = regions(data,truth)
    e = 10*np.linalg.norm(f-ref,axis=0)
    mapped = sample(lung[0],grid+f)
    overlap = 1-2*np.sum(mapped*lung[1])/(np.sum(mapped**2)+np.sum(lung[1]**2))
    dice = 2*np.sum((mapped>=.5)&(lung[1]>=.5))/(np.sum(mapped>=.5)+np.sum(lung[1]>=.5))
    dets = []
    rigid = []
    for flow,mask in ((f,data[3]),(b,data[2])):
        det = jacobian_determinant(flow.transpose(1,2,3,0))
        dets.append([det.min(),det.max()])
        F = np.stack([np.gradient(c) for c in grid+flow])[:,:,mask>0]
        strain = np.einsum('ijn,ikn->jkn',F,F)-np.eye(3)[:,:,None]
        rigid.append(np.mean(abs(det[mask>0]-1)+.5*np.linalg.norm(strain,axis=(0,1))))
    core = roi & ~shell
    bending = np.stack([np.roll(f,1,i)+np.roll(f,-1,i)-2*f for i in (1,2,3)])[:,:,core]
    score = [e[roi].mean(),e[tree].mean(),e[shell].mean(),overlap,np.mean(rigid),np.linalg.norm(bending,axis=(0,1)).mean()]
    return np.array(score), np.array([np.min(dets),np.max(dets),dice,max(rigid)])
