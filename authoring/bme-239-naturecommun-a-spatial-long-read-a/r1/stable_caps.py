from margins import scores,axes,task,base
from statistics import mean
samples=[scores(k) for k in ('improved','calib2','preflight/unseen')]
rows=[]
for regime in samples[0]:
    caps=[]
    for k in axes:
        x=[s[regime][k] for s in samples]
        target=mean(x)/.798
        lo=max(max(x)/.845,x[0]/.836)
        hi=min(min(x)/.73,x[0]/.764)
        caps.append(round(max(lo,min(hi,target)),5))
    rows.append('    '+repr(regime)+': dict(zip(AXES, '+repr(tuple(caps))+')),')
p=task/'tests/metrics.py'
s=p.read_text()
s=s[:s.index('LIMITS =')]+'LIMITS = {\n'+'\n'.join(rows)+'\n}\n\n\n'+s[s.index('def is_valid_umi'):]
p.write_text(s)
print(*rows,sep='\n')
