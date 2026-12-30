import sys
sys.path[:0]=['/tests','/workspace']
import numpy as np
import torch
from evaluation_hook import Decoder, _track_volume_single_direction
import evaluation_hook as mod
from grade import generate, score, group, area
torch.manual_seed(0)
net=Decoder().eval()
finish=mod.finish
for r in (4,):
    for i in range(8):
        (vol,det,meta),truth=generate(74051221,r,i)
        records=[]
        def note(history,spacing,series):
            fin=finish(history,spacing,series)
            records.append((fin is not None,history))
            return fin
        mod.finish=note
        frames=((z,img,det[det[:,0]==z,1:]) for z,img in enumerate(vol))
        pred=_track_volume_single_direction(net,frames,tuple(meta[:3]),float(meta[3]))
        s=score(pred,truth,meta[0])
        if True:
            print('case',r,i,s[10],round(s[0]/s[5],3))
            for a,g0,g1,G in group(truth):
                ref=(a[:2]+a[3:5])/2
                near=[]
                for keep,h in records:
                    center=(h[:,1:3]+h[:,3:5])*.5
                    if min(np.linalg.norm(center-ref,axis=1))<5 and h[0,0]<g1 and h[-1,0]>=g0:
                        near.append((keep,h))
                if not any(keep and h[0,0]==g0 and h[-1,0]==g1-1 and np.max(np.linalg.norm((h[:,1:3]+h[:,3:5]-G[:,:2]-G[:,2:])*0.5,axis=1))<1 for keep,h in near):
                    print(' GT',g0,g1-1,ref.round(1),(G[:,2:]-G[:,:2]).mean(1).round(1))
                    for keep,h in near:
                        print('   ',keep,int(h[0,0]),int(h[-1,0]),(h[:,3:5]-h[:,1:3]).mean(1).round(1),h[:,5].round(2))
