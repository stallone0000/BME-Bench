from verify_evidence import *
assert (here/'release.sha256').read_bytes()==(here/'freeze.sha256').read_bytes()
seed=int((here/'independent.seed').read_text())
assert seed not in [6049327,int((here/'held.seed').read_text()),int((here/'blind.seed').read_text())]
label=f'tune-{seed}'
r=read(label)
assert r['seed']==seed
assert (here/(label+'.log')).read_text().splitlines()[:2]==(here/'dev1.log').read_text().splitlines()[:2]
assert r['reward']==1 and r['counts']['pass']==71 and r['timings']['total_sec']<=150
margins=[]
for vals,limits in zip(both(r),[pooled,regime]):
    margins.append({k:100*(1-x/limits[k]) for k,x in zip(axes,vals)})
    print(margins[-1])
print('Independent reward',r['reward'],'seconds',r['timings']['total_sec'])
