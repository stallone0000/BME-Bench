import numpy as np,json
s=np.array([json.loads(x) for x in open('scans')])
s=s[:(len(s)//24)*24].reshape(-1,8,3,6).transpose(2,0,1,3)[[0,2,1]]
top=np.sort(s,axis=2)
for j,z in [('Mean',s.mean(axis=2)),('Median',np.median(s,axis=2)),('Trim',top[:,:,1:-1].mean(axis=2)),('Log',np.exp(np.log(s).mean(axis=2))),('RMS',np.sqrt((s**2).mean(axis=2)))]:
    a=z.max(axis=1)
    caps=a[:2].max(axis=0)/.845
    print(j, np.round(caps,6),np.round(100*(1-a[:2].min(axis=0)/caps),1),np.where((z[2]>caps).sum(axis=1)>=2)[0])
    print('dev and stress',np.round(a[:2],5))
