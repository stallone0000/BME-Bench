from verify_evidence import *
seed=int((here/'release.seed').read_text())
assert seed not in (6049327,1930172121,3722179864,2761127434,1418725165)
name=f'tune-{seed}'
result=read(name)
assert result['seed']==seed
assert (here/(name+'.log')).read_text().splitlines()[:2]==(here/'dev1.log').read_text().splitlines()[:2]
assert result['reward']==1 and result['counts']['pass']==71 and result['timings']['total_sec']<=150
assert len(rows(result))==8
margins=[]
for vals,limits in zip(both(result),[pooled,regime]):
    margins.append({k:100*(1-x/limits[k]) for k,x in zip(axes,vals)})
    print(margins[-1])
print('Independent reward',result['reward'],'seconds',result['timings']['total_sec'])
