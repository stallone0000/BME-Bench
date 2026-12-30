import sys,re,collections
from pathlib import Path
base=Path(__file__).resolve().parent
t=base.parents[2]/'tasks'/base.parent.name
sys.path.insert(0,str(t/'tests'))
import sim,metrics
for k,cap in metrics.LIMITS.items():
    line=next(line for line in (t/'environment/CONTRACT.md').read_text().splitlines() if line.startswith('| '+k+' |'))
    assert list(map(float,line.split('|')[2:-1]))==list(cap.values())
print('All 35 limits match')
for seeds in [4187110,int((base/'validation-seed').read_text())]:
    for i,reg in enumerate(sim.REGIMES):
        totals=collections.Counter()
        for p in range(sim.PANELS):
            tags,short,waves,truth=sim.generate_panel(reg,seeds+i*100+p)
            assert len(set(tags))==len(tags)<=128 and all(re.fullmatch('[ACGT]{14}',b) for b in tags)
            assert len(waves)==4 and sum(map(len,waves))==len(truth)<=12000
            keys={(g,b,u) for g in short for b,u,d in short[g]}
            assert len(keys)==sum(map(len,short.values()))<=12000
            assert all(metrics.is_valid_umi(u) and b in tags and type(d) is int and d>0 for g in short for b,u,d in short[g])
            assert len(set(truth))==1200 and len({k[0] for k in truth}|set(short))<=16
            seen=set()
            offset=0
            for wave in waves:
                now=set(truth[offset:offset+len(wave)])
                totals['return_events']+=len(now&seen)
                seen.update(now)
                offset+=len(wave)
            for (g,ex,s,q),(h,b,u) in zip(sum(waves,[]),truth):
                assert g==h and b in tags and metrics.is_valid_umi(u)
                assert len(s)==len(q)==240 and 5<=min(q)<=max(q)<=23 and re.fullmatch('[ACGT]+',s)
                assert len(ex) in [2,3] and all(0<=l<r<=4096 for l,r in ex)
                assert sum(r-l for l,r in ex)>=240 and all(a[1]<b[0] for a,b in zip(ex,ex[1:]))
            totals.update(reads=len(truth),cross=len(keys&set(truth)),extra=len(keys-set(truth)),missing=len(set(truth)-keys))
        print(seeds,reg[0],dict(totals),flush=True)
