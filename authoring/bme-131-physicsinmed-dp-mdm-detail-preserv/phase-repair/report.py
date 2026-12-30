from check import *
from hashlib import sha256
import sys
base=here.parent
r=(here/'intro.md').read_text()
fields=['Detail','Unseen','Decay','Calibration','Inlier']
labels=['Pooled','Staggered','Periodic','Late','Bursts']
def table(header):
    return '\n| '+' | '.join(header)+' |\n|'+'---|'*len(header)+'\n'
def row(values): return '| '+' | '.join(map(str,values))+' |\n'
def resource(name):
    p=here/name
    d=load(name)
    elapsed=(p/'results.json').stat().st_mtime-(p/'hashes').stat().st_mtime
    rss=max(c.get('rss',0) for c in d['cases'])
    mem=int((p/'memory').read_text())
    return elapsed,rss,mem
r+='''
## Offline Docker verification

The final runs used the authorized ARM64 imaging base, root for setup,
unprivileged workers, no network, two CPU cores, 3 GiB and no GPU.
Development uses seed 392911 + i. The final independent holdout uses
84529031 + i, changing the random stream for the entire acquisition.
Only the seed expression changes in the container's temporary copy.
Elapsed seconds span staged hash output to copied results, including
interpreter startup. Memory figures are peak MiB. Every run requires
integrity, 24 individual passes, a byte-identical replay and the mean.
'''
r+=table(['Suite','Passed','Reward','Seconds','Worker RSS','Cgroup','Timeout factor'])
suites=['verified-dev','verified-holdout']
names=[f'{s}-{i}' for s in suites for i in (1,2)]
for name in names:
    d=load(name)
    sec,rss,mem=resource(name)
    assert (here/name/'hashes').read_text().splitlines()[:5]==(here/names[0]/'hashes').read_text().splitlines()[:5]
    assert d['counts']['pass']==27 and mem<3*2**30 and (here/name/'reward.txt').read_text().strip()=='1.0'
    r+=row([name,'27/27',1,f'{sec:.3f}',f'{rss/2**20:.2f}',f'{mem/2**20:.2f}',f'{600/sec:.2f}×'])
r+='''
The next table reports 100 × (1 − error / ceiling) in percent, with
each protocol row using its worst train separately for each metric.
The pooled row uses the arithmetic mean. Each axis binds at the
smallest margin across the five rows. Larger reserves on individual
protocols are reported separately. Repeated runs match all unrounded
metrics exactly.
'''
r+=table(['Suite','Scope']+fields)
binding=[]
for name in suites+['fixed-fresh','fixed-blind']:
    d=load(name+'-1')
    assert [c.get('metrics') for c in d['cases']]==[c.get('metrics') for c in load(name+'-2')['cases']]
    m=margins(summary(d))
    worst=list(map(min,zip(*m)))
    if name in suites: binding+=worst
    else: assert min(worst)>=15
    for label,x in zip(labels+['Binding'],m+[worst]):
        r+=row([name,label]+[f'{y:.3f}' for y in x])
r+='''
## Control results

Counts by metric exclude the pooled verdict. Protocol counts are
numbers of failed trains in staggered, periodic, late and bursts order.
'''
r+=table(['Control','Passed','Reward']+fields+['Protocols','Trains failing ≥2 axes'])
controls={}
for name in ['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline','independent_sense','r0_winner']:
    source=name if name=='r0_winner' else 'verified-'+name
    d=load(source)
    controls[name]=float((here/source/'reward.txt').read_text())
    for i,c in enumerate(d['cases'][1:25]):
        assert c['passed']==all(v<=u for v,u in zip(c['metrics'].values(),limits[1+i//6]))
    assert d['cases'][-1]['passed']==all(v<=u for v,u in zip(d['cases'][-1]['metrics'].values(),limits[0]))
    assert controls[name]==0 and d['counts']['pass']<27
    counts,protos,both=failures(d)
    r+=row([name,str(d['counts']['pass'])+'/27',0]+counts+[','.join(map(str,protos)),len(both)])
    if name=='strong_competent_baseline':
        regimes=len(set(i%6 for i in both))
r+='''
The untouched starter and extra-file bypass share the same staged path.
The decoupled implementation uses per-echo TV. The coupled classical
control received the same branch and decay repairs as the oracle. It estimates
affine trajectories robustly and uses joint chemical variable projection
with a different decay regularizer, background threshold and gain schedule.
The independent SENSE control uses Role B's unchanged navigator,
iteratively reweighted conjugate gradients and decay shrinkage. The
previous round's recovered winner was replayed in the initial image.
All its per-train and pooled verdicts are rechecked against the final
limits here. The other five controls ran directly on the final image.

See phase-repair/frozen for all 18 SHA-256 digests. Build from the task
environment with the authorized dev tag and run phase-repair/final.sh
from this authoring directory. Each output folder contains the actual
staged hashes, reward, raw verifier JSON and cgroup peak. Run the
turn-test.sh and physics.sh scripts from the benchmark root.
These are direct Docker receipts. The historical Harbor jobs predate
the repair.
'''
(base/'A-REPORT.md').write_text(r)
print(binding,regimes)
if '--ready' in sys.argv:
    assert min(binding)>=18 and max(binding)<=24 and regimes>=4
    for line in (here/'frozen').read_text().splitlines():
        h,f=line.split()
        assert sha256((task/f).read_bytes()).hexdigest()==h
    status=json.loads((here/'previous-status.json').read_text())
    for k in ['dev_seed','validation_seeds','margin_percent','oracle_max_seconds','runtime_headroom','protocols','evidence']:status.pop(k)
    sec=max(resource(n)[0] for n in names)
    assert sec<=120
    status['real_system_mechanisms'].append('field-bounded relative phase selection with both intermediate echoes')
    status.update(controls=controls,wrong_controls_failed=len(controls),strong_baseline_failed_regimes=regimes,oracle_passes=len(names),oracle_trials=len(names),oracle_max_seconds=sec,runtime_headroom=600/sec,dev_seed=392911,validation_seeds=[84529031],binding_margin_percent=[min(binding),max(binding)],protocols=labels[1:],evidence='phase-repair/')
    (base/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
