import numpy as np
import torch
from scipy.special import expit
from src.engine import adapt, deploy
from src.utils.util import warp_image_with_flow


def evaluate(sample,flow,soft):
    (data,z,motion), (other,gt,truth) = sample
    w = adapt(*data,flow,soft)
    l = deploy(*map(torch.as_tensor,other[1::2]),w).numpy()
    p, mask, ref = expit(l), l>0, gt>0
    count = mask.sum((1,2))
    area = ref.sum((1,2))
    dice = (mask^ref).sum((1,2))/(count+area)
    warped = warp_image_with_flow(torch.from_numpy(p[:-1,None]),truth)[:,0].numpy()
    band = abs(gt[1:])<=3
    flicker = np.abs(warped-p[1:])[band].mean()
    epe = np.linalg.norm(flow-motion,axis=1)[z[1:]>=-5].mean()
    target = np.abs(soft-expit(z))[abs(z)<=3].mean()
    tail = np.quantile(abs(p-expit(gt))[abs(gt)<=3],.95,method='higher')
    dy,dx = np.gradient(flow,axis=(2,3))
    det = (1-dx[:,0])*(1-dy[:,1])-dy[:,0]*dx[:,1]
    safety = [det.min(),det.max(), np.max(abs(count/area-1)), dice.max()]
    return [epe,target,dice.mean(),flicker,tail], safety
