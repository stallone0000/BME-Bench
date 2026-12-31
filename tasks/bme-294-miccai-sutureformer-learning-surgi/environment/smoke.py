"""One import and shape check with an idealized dry run."""
import cv2
import numpy as np
import torch
from stream import configure, make_batch
from evaluator import Evaluator, Navigator

configure()
theta = np.linspace(0,2.4,17)
bank = 27*np.stack([np.cos(theta),np.sin(theta)],1)
xy = np.rint(bank[:5]+[550,410]).astype('i')
frames = np.empty((5,128,128,3),dtype='uint8')
frames[:] = (142,66,59)
for frame,p,a in zip(frames,xy,theta):
    arc = a-np.linspace(0,np.pi,80)
    pixels = np.stack([np.cos(arc),np.sin(arc)],1)*27+[614,474]-p
    cv2.polylines(frame,[np.rint(pixels).astype('i')],False,(190,211,232),2)
record = frames,xy,np.array([1,.9,1,.9,1]),np.tile(bank,(24,1,1)),np.zeros((25,21,3)),np.zeros((24,17,2))
record += np.zeros((24,17,10,4)), np.zeros((24,17,3)), np.zeros((12,10,4))
with torch.inference_mode():
    outputs = Evaluator(Navigator().eval())._rollout_batch(make_batch([record]))
    for value,width in zip(outputs,(2,10,2)):
        assert value.shape==(1,12,width) and value.dtype==torch.float32
        assert value.isfinite().all()
print("Interface OK")
