import json,ast,re,hashlib
from pathlib import Path
from compare import read as load_log
def read(name):
    return load_log(name if "/" in name else "final/"+name)
A=Path(__file__).resolve().parent
T=A.parents[1]/'tasks'/A.name
code=(T/'tests/check.py').read_text()
pool,cap=[ast.literal_eval(re.search(name+r' = np.array\((.*)\)',code).group(1)) for name in ('POOL','CAP')]
n=int(re.search('REPS = (.*)',code).group(1))
runs=['dev1','dev2','holdout1','holdout2','replication1','replication2']
ctrl=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
def score(s):
    return Path('final',s+'.log').read_text().strip().splitlines()[-1]
assert all(score(s)=='1.0' for s in runs)
assert all(score(s)=='0.0' for s in ctrl)
dev,dev2,fresh,fresh2,rep,rep2=map(read,runs)
for a,b in [(dev,dev2),(fresh,fresh2),(rep,rep2)]:
    for k in ['pooled','metrics','bounds','digest']:
        assert a[k]==b[k]
assert dev['digest'] != fresh['digest']
strong=read(ctrl[-1])
def failed(m):
    return [sum(x>y for x,y in zip(row,cap)) for row in m['metrics']]
count=sum(i>=2 for i in failed(strong))
assert count>=4
def row(data):
    print('| '+' | '.join(f'{x:.6f}' if type(x)==float else str(x) for x in data)+' |')
def gap(x,y):
    return f'{100*(1-x/y):.2f}%'
names=['Clock','Bilateral','Total','Transfer','Rate']
print(Path('intro.md').read_text().replace('NREPS',str(n)))
print('## Oracle results\n')
print('Margins are unused fractions of upper limits, 100 × (limit − error) / limit. Values below are rounded for presentation. The verifier uses full precision.\n')
row(['Limit','Ceiling','Development','Margin','Independent','Margin'])
print('|---|---:|---:|---:|---:|---:|')
for label,lim,calc in [('Pool',pool,lambda m:m['pooled']),('Worst regime',cap,lambda m:list(map(max,zip(*m['metrics']))))]:
    for a,b,c,d in zip(names,lim,calc(dev),calc(fresh)):
        row([label+' '+a,b,c,gap(c,b),d,gap(d,b)])
print()
row(['Pass','Reward','Seconds','MiB peak','Timeout multiple','Min foot BW','Min total BW','Max total BW'])
print('|---|---:|---:|---:|---:|---:|')
for r in runs:
    m=read(r)
    assert m['elapsed']<120 and int(m['peak'])<3*2**30
    row([r,score(r),round(m['elapsed'],3),round(int(m['peak'])/2**20,2),round(600/m['elapsed'],2),*m['bounds']])
print('''
All six passes met the two-hook integration gate, shapes, finiteness, clock offset and slope checks, per-frame nonnegativity tolerance and 0.45–1.65 BW total envelope. These are Boolean checks with no percentage margin. The digest covers both complete time maps and reconstructed force outputs in trial order. Each pair was bitwise identical.
''')
print('Development pair `'+dev['digest']+'`\n')
print('Independent pair `'+fresh['digest']+'`\n')

print('Calibration replication pair '+rep['digest']+'\n')
print('## Negative controls\n')
row(['Control','Reward',*names,'Failed pools','Regimes failing ≥2'])
print('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
for s in ctrl:
    if s in ctrl[:2]:
        row([s,score(s),*['—']*7])
    else:
        m=read(s)
        row([s,score(s),*m['pooled'],sum(x>y for x,y in zip(m['pooled'],pool)),sum(i>=2 for i in failed(m))])
print('''
The untouched workspace passes smoke. A separate executable estimator rotates pelvic data and estimates loading from vertical acceleration and lateral balance but leaves the integration points untouched. Both are rejected before scoring. The static control uses per-device median lag, the actual frozen estimator and a bounded contact gate. The strong implementation uses iteratively reweighted curvature smoothing, banded solves with bounded extrapolation, robust sensor despiking, participant-specific lagged multichannel ridge estimation of total and share, nonlinear prior features, zero-phase filtering and constrained load redistribution. Both integrated controls met structural and force bounds. Their failures were quantitative.
''')
for label,m in [('Strong baseline',strong),('Development oracle',dev),('Independent oracle',fresh)]:
    print('### '+label+'\n')
    row(['Regime',*names,'Exceeded caps'])
    print('|---|---:|---:|---:|---:|---:|---:|')
    for i,(v,k) in enumerate(zip(m['metrics'],failed(m))):
        row([i,*v,k])
    print()
print('## Additional calibration checks\n')
print('Each prior cohort passed twice with matching digests. The rounds directory holds the first two pairs. The final directory holds replication and all final verification runs. The margins below apply final published limits to the recorded values.\n')
row(['Cohort','Axis','Mean','Pool margin','Max','Cap margin'])
print('|---|---|---:|---:|---:|---:|')
for cohort in ['unseen','blind','replication']:
    prefix='rounds/' if cohort!='replication' else 'final/'
    m=read(prefix+cohort+'1')
    assert m['digest']==read(prefix+cohort+'2')['digest']
    for a,b,c,d,e in zip(names,m['pooled'],pool,map(max,zip(*m['metrics'])),cap):
        row([cohort,a,b,gap(b,c),d,gap(d,e)])
print('\nThe standalone module was also called independently on one phantom walk and produced a finite 2048 × 2 array. See bypass_check.log. Its integration failure is independent of accuracy.')
