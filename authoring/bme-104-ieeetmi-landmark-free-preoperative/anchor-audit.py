import numpy as np
import phantom
from observability import validate
records=[]
def inspect(raw,*args):
    records.append(validate(raw,*args))
    if len(records)>1: return
    P,scale,clean,hit,bary,spikes,bad,residual=args
    hidden=np.setdiff1d(np.arange(len(P)),raw['F'][hit[clean>0]])
    for fault in ['dilation','hidden','bias','residual']:
        altered={k:v.copy() for k,v in raw.items()}
        e=residual.copy()
        if fault=='dilation':
            altered['bulk'][:,:,0]=.003*raw['V']
        elif fault=='hidden':
            altered['local'][:,:,0]=0
            altered['local'][hidden[:150],2,0]=.6/raw['gate'][hidden[:150]]
            assert len(hidden)>=150
        elif fault=='bias':
            altered['depth'][raw['depth']>0]+=.01/scale
        else:
            e+=.003*raw['V']
        try: validate(altered,*args[:-1],e)
        except ValueError as exc: print(fault,'rejected',exc)
        else: raise AssertionError(fault)
phantom.validate=inspect
for i in range(36):
    phantom.acquisition(*divmod(i,3))
print('joint count, anchor, minimum singular value, abs bias, dilation')
for r in [np.min(records,axis=0),np.max(records,axis=0)]:print(r.tolist())
