import numpy as np
from torch import nn
from scipy.ndimage import gaussian_filter1d

class ECGHeartBeatRepresentation(nn.Module):
    def forward(self, heartbeats_tensor, rr):
        rr = rr.numpy()/250.
        raw = heartbeats_tensor.numpy()[:,:,:,[0,1,6,7,8,9,10,11]]
        # Remove baseline on the circular beat, suppress mains and muscle.
        x = gaussian_filter1d(raw,.9,axis=2,mode='wrap')
        x -= gaussian_filter1d(x,19,axis=2,mode='wrap')
        scale = np.maximum(.2,np.ptp(x,axis=2,keepdims=True))
        norm = (x/scale).clip(-1,1)
        a = np.median(norm,axis=1)
        # Select beats matching the within-record median and weight by residual.
        dist = np.mean((norm-a[:,None])**2,axis=(2,3))
        weight = 1/(.0005+dist)**2
        weight /= weight.sum(1,keepdims=True)
        def pool(y):
            return .5*np.median(y,axis=1)+.5*np.einsum('nb,nb...->n...',weight,y)
        template = pool(norm)
        # Second view in physical milliseconds, preserving QRS duration.
        pos = (np.arange(-.064,.45,.006)*160/rr[:,:,None])%160
        idx = pos.astype(int)
        j,k = np.indices(rr.shape)
        def gather(ix):
            return norm[j[:,:,None],k[:,:,None],ix%160]
        aligned = pool(gather(idx)+(pos-idx)[...,None]*(gather(idx+1)-gather(idx)))
        act = aligned[:,:25]
        t = aligned[:,35:79]
        env = np.mean(t**2,axis=2)
        center = np.argmax(env,1)
        tvec = t[np.arange(len(t)),center]
        morph = np.column_stack((rr.mean(1),rr.std(1),center,tvec,t.max(1),t.min(1),
                                 act.max(1),act.min(1),np.abs(act).mean(1),
                                 pool(scale)[:,0]))
        return [template[:,::3],aligned,act,t,morph]
