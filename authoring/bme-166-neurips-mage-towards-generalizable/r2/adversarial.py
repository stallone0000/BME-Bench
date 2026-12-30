"""Check numerical safety independently of the in-domain scoring gate."""
from instrument import Instrument
from workload import generate_recording,REGIMES,score_epoch
import torch
import numpy as np
torch.manual_seed(4981)
ref=Instrument(800)
epochs=generate_recording(ref,REGIMES[-1],8)
rng=np.random.default_rng(8023)
for kind in ['periodic','two10','iid','cross10','merged16']:
    receiver=Instrument(800).patch_embed
    for ep,data in enumerate(epochs if kind=='merged16' else epochs[:2]):
        x=data['x']
        mask=data['mask'].copy()
        if ep==0 or kind!='merged16':
            for ch in range(19):
                for tile in mask[0,ch].reshape(-1,50):
                    tile[:]=False
                    if kind=='periodic':
                        tile.reshape(10,5)[:,:2]=True
                    elif kind=='iid':
                        tile[rng.choice(50,20,replace=False)]=True
                    elif kind=='two10':
                        i,j=rng.integers([1,26],[14,39])
                        tile[i:i+10]=tile[j:j+10]=True
                    elif kind=='cross10':
                        i,j=rng.integers([8,26],[17,39])
                        tile[:5]=tile[-5:]=tile[i:i+5]=tile[j:j+5]=True
                    elif ch==17:
                        i=rng.integers(10,37)
                        tile[:8]=tile[-8:]=tile[i:i+4]=True
                if kind=='merged16' and ch!=17: mask[0,ch]=data['mask'][0,ch]
        received=x.copy()
        received[mask]=np.nan
        assert (mask.reshape(-1,50).sum(1)==20).all()
        y=receiver.recover(received,data['indices'],data['side'],data['sigma'])
        power=np.max(np.abs((y.astype('d')**2).mean(-1)-1))
        v=score_epoch(ref,x,y,mask)['voltage']*1e6
        print(kind,ep,round(v,3),abs(y).max(),power,flush=True)
        assert np.all(np.isfinite(y)) and np.max(np.abs(y))<=12 and power<=2e-7 and np.array_equal(y[~mask],received[~mask])
        assert v < 3000
