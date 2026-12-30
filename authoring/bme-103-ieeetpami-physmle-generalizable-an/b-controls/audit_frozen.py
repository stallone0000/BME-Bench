import json,numpy as np, torch,camera,MyLoss
from phantom import packet,REGIMES,C
j=json.load(open('/evidence/results.json'))
diff=[]
for i,name in enumerate(REGIMES):
 for k in range(5):
    (obs,g,pos,a,c),(ref,b,h)=packet(i,k)
    raw=np.pad(obs,[(0,0),(0,0),(0,3)])
    rgb,e,*est=camera.run(raw,np.zeros_like(raw),g,pos,a,c)
    def normalize(x):
        x=torch.tensor(x[1,60:-60])[None,None]
        return (x-x.mean())/x.std(correction=0)
    loss=MyLoss.P_loss3()(normalize(ref),normalize(rgb)).item()
    optical=np.sqrt(((rgb-ref)[:,60:1740]**2).sum()/(ref[:,60:1740]**2).sum())
    def near(x,y):
        return np.mean([min(400,min(abs(y-p))*100/3) for p in x if 60<=p<1740])
    delta=abs(h-est)
    actual=np.r_[loss,optical,(near(b,e)+near(e,b))/2,delta.mean(1),delta.max(1)]
    case=j['cases'][6*i+k]
    expected=np.r_[list(case['errors'].values()),case['max_center']]
    diff.append(abs(actual-expected))
print('Max absolute deviations across 60 packets',np.max(diff,axis=0))
assert np.max(diff)<1e-8
