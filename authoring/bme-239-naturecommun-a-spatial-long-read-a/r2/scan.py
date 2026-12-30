from pathlib import Path
from collections import Counter,defaultdict
import sys,re
root=Path(__file__).resolve().parents[1]
task=root.parents[1]/'tasks'/root.name
sys.path.insert(0,str(task/'tests'))
import sim,grade
lines=(task/'environment/CONTRACT.md').read_text().splitlines()
for k,v in sim.LIMITS.items():
    line,=[l for l in lines if l.startswith('| '+k+' |')]
    assert [float(x) for x in line.split('|')[2:-1]]==[v[m] for m in sim.METRIC_ORDER]
for m in sim.METRIC_ORDER:
    assert sim.LIMITS['pooled'][m] < sum(sim.LIMITS[r][m] for r in sim.REGIME_ORDER)/len(sim.REGIME_ORDER)
print('All 25 limits match. Each pooled ceiling binds independently.')
for seed in [8159237,int((Path(__file__).parent/'validation/seed').read_text())]:
    for reg in sim.REGIME_ORDER:
        totals=Counter()
        for p in range(sim.PANELS):
            trial=sim.generate_panel(reg,p,seed)
            tags,short,waves,truth,starts=[trial[k] for k in ('whitelist','short_reads','batches','truth_by_read','starts')]
            assert len(set(tags))==len(tags)<=128 and all(re.fullmatch('[ACGT]{14}',b) for b in tags)
            assert len(waves)==4 and sum(map(len,waves))==len(truth)<=12000
            keys={(g,b,u) for g in short for b,u,d in short[g]}
            assert len(keys)==sum(map(len,short.values()))<=12000
            assert keys=={(g,b,u) for g in starts for b,u in starts[g]}
            assert all(type(x)==int and 0<=x<4096 for g in starts for x in starts[g].values())
            assert all(grade._valid_umi(u) and b in tags and type(d) is int and d>0 for g in short for b,u,d in short[g])
            T={k for k in truth if k[1] is not None}
            assert len(T)==800 and len({k[0] for k in truth}|set(short))<=16
            seen=set()
            offset=0
            for wave in waves:
                now=set(truth[offset:offset+len(wave)])&T
                totals['returns']+=len(now&seen)
                seen.update(now)
                offset+=len(wave)
            ends=defaultdict(list)
            for (g,ex,s,q),(h,b,u),blocks in zip(sum(waves,[]),truth,trial['blocks_by_read']):
                assert g==h and blocks==ex
                if b is None:
                    assert u is None
                    totals['recombinants']+=1
                else:
                    assert b in tags and grade._valid_umi(u)
                    ends[g,b,u].append(ex[-1][1])
                assert len(s)==len(q)==240 and 5<=min(q)<=max(q)<=23 and re.fullmatch('[ACGT]+',s)
                assert len(ex) in [2,3] and all(0<=l<r<=4096 for l,r in ex)
                assert sum(r-l for l,r in ex)>=240 and all(a[1]<b[0] for a,b in zip(ex,ex[1:]))
            assert all(max(v)-min(v)<=8 for v in ends.values())
            totals.update(reads=len(truth),matched=len(keys&T),extra=len(keys-T),missing=len(T-keys))
        print(seed,reg,dict(totals),flush=True)
