"""One interface check. No targets, scores or adaptation data."""
import cv2
import torch
import numpy as np
from src.pipeline import calibrate

cv2.setNumThreads(1)
torch.set_num_threads(1)
rng = np.random.default_rng(7)
y,x = np.indices((32,40))
l = np.stack([8-np.hypot(y-16,x-k) for k in (19,20,21)]).astype('f')
images = rng.uniform(.1,.5,l.shape).astype('f')
features = rng.normal(size=(3,12,32,40)).astype('f')
flow,soft = calibrate(images,l,l[:,:,::-1].copy(),features)
for v,shape in [(flow,(2,2,32,40)),(soft,l.shape)]:
    assert isinstance(v,np.ndarray) and v.shape == shape and v.dtype == np.float32
    assert np.isfinite(v).all()
assert soft.min()>=0 and soft.max()<=1
print("Interface OK")
