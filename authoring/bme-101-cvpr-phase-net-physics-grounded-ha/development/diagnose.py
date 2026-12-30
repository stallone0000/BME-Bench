from camera import *
from spatial import SpatialAttentionHead
from temporal import PulseTracker
from core import Readout
import torch
with torch.no_grad():
 for i in [3,4,11]:
    for j in range(2):
        frames, pulse, rate, artifact, gaps = film(i,j)
        model=SpatialAttentionHead(8)
        l = np.stack([model(f) for f in frames])
        op=Readout().double()
        if i==3 and j==0: print(op.state_dict())
        feat,w=op(torch.tensor(frames),torch.tensor(l))
        print("feature",feat[:2], "w",w.max(), "logit",l[0,0,:4])
        tracker=PulseTracker(4)
        estimates=[]
        for k,r in enumerate(feat.numpy()):
            x,b=tracker(r)
            if k>=60:
                estimates.append([k,x-pulse[k-6],b-rate[k-6],tracker.x[7]*60,rate[k-6],*np.hypot(tracker.x[:6:2],tracker.x[1:6:2])])
        E=np.array(estimates)
        print(i,j, 'gaps',np.flatnonzero(np.diff(gaps)))
        print(np.sqrt(np.mean(E[66:,1]**2)),abs(E[66:,2]).mean())
        for row in []:
            if np.std(row[:,1])>.2 or abs(row[:,2]).max()>5:
                print(np.round(row[np.argmax(abs(row[:,1]))],2))
