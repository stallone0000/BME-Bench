"""Verify full-precision receipts and emit private Role A evidence."""
from pathlib import Path
import hashlib,json,re,sys
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
def load(name):
    return json.loads((a/name).read_text())
limits=load('limits.json')
names=['Image','Fast recovery','Motion','Reference regret','Refresh','Interval']
regimes=['Mixed contraction','Probe drift','Hyperdynamic shortening','Decorrelating scatter','Moving shadow','Phase acceleration','Lateral correction with leaflet motion','Twist and axial recoil']
controls=['r0_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop']
contract=(t/'environment/CONTRACT.md').read_text()
rows=re.findall(r'^\| ([^|]+) \| (0\.\d+) \| (0\.\d+) \|$',contract,re.M)
assert [r[0] for r in rows]==names
assert [list(map(float,x)) for x in list(zip(*rows))[1:]]==limits
for l in ((a/'freeze.sha256').read_text()+(a/'round0/submission.sha256').read_text()).splitlines():
    h,path=l.split('  ')
    assert hashlib.sha256((a/path).read_bytes()).hexdigest()==h
public=(a/'PUBLIC-HANDOFF.md').read_text()
for path in list((t/'environment').iterdir())+[t/'task.toml',t/'instruction.md']:
    assert f'{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(t)}' in public
old=load('round0/harbor-winner.json')
again=json.loads('{'+(a/'round0/replay.log').read_text().split('\n{',1)[1])
assert old['reward']==again['reward']==1 and again['counts']['pass']==141
for k in ['pooled_metrics','regime_metrics']:
    assert old[k]==again[k]
assert (t/'solution/solve.sh').stat().st_mode&0o111
def receipt(n):
    lines=(a/f'results/{n}.log').read_text().splitlines()
    peak=int(lines[-1])/2**20
    assert peak<3072
    obj=json.loads(lines[-2])
    runtime=next((float(l.split()[1]) for l in lines if l.startswith('total_seconds ')),0)
    if runtime:
        assert len(obj['regimes'])==8 and all(len(row)==6 for row in obj['regimes'])
        assert 'edges ok' in lines
        assert obj['failed']==[j for j,v in enumerate(obj['pooled']) if v>limits[0][j]]
        assert obj['regime_failures']==[sum(v>c for v,c in zip(row,limits[1])) for row in obj['regimes']]
        assert obj['reward']==float(not (obj['failed'] or sum(obj['regime_failures'])))
    return obj,runtime,peak
def margins(values,scope):
    return [100*(1-x/y) for x,y in zip(values,limits[scope])]
def row(*items):
    return '| '+' | '.join(map(str,items))+' |'
def table(*headers):
    return '\n'+row(*headers)+'\n'+row(*(['---']*len(headers)))
report=[(a/'engineering.md').read_text(),'## Evidence from the final Docker image',
        table('Suite','Key','Elapsed seconds','Peak MiB','Trace SHA-256')]
data={}
scores={}
binding=[]
other=[]
times=[]
for suite in ('dev','fresh'):
    d,sec,peak=receipt(suite+'1')
    dup,s2,p2=receipt(suite+'2')
    assert d==dup and d['reward']==1 and d['key']==int((a/f'{suite}.key').read_text())
    assert 0<min(sec,s2) and max(sec,s2)<150
    times.extend((sec,s2))
    report.append(row(suite,d['key'],f'{sec:.2f}, {s2:.2f}',f'{peak:.2f}, {p2:.2f}',d['trace']))
    scores[suite]=d
    data[suite]=[d['pooled'],list(map(max,zip(*d['regimes'])))]
    for scope in (0,1):
        vals=margins(data[suite][scope],scope)
        print(suite,scope,[round(x,3) for x in vals])
        binding.extend(vals)
    for v in d['regimes']:
        other.extend(margins(v,1))
assert scores['dev']['trace']!=scores['fresh']['trace'] and scores['dev']['key']!=scores['fresh']['key']
print('all margins',min(other),max(other))
assert min(binding)>=15 and max(binding)<=24
assert min(other)>=15 and max(other)<=28
report.append(f"""
All four runs earned 1.0. Their paired traces and raw metric vectors matched exactly. The slowest full private gate took {max(times):.2f} s, giving {600/max(times):.2f}× headroom against 600 s. Times cover the private verification process from interface checks through evaluation. The smoke check and container startup are separate.

## Pooled and regime locks

Margin equals 100 × (1 − loss / ceiling). Worst is the maximum ten-cine loss per axis. Margins across pooled and worst locks span {min(binding):.2f}% to {max(binding):.2f}%. Across all 96 individual regime comparisons they span {min(other):.2f}% to {max(other):.2f}%. Grading uses unrounded values.
""")
report.append(table('Lock','Metric','Limit','Dev','Margin','Fresh','Margin'))
for i,scope in enumerate(['Pooled','Worst']):
    for j,axis in enumerate(names):
        vals=[]
        for k in data:
            vals.extend([f'{data[k][i][j]:.8f}',f'{margins(data[k][i],i)[j]:.2f}%'])
        report.append(row(scope,axis,limits[i][j],*vals))
for suite,d in scores.items():
    report.extend(['\n### '+suite.capitalize(),table('Regime',*names)])
    for reg,v in zip(regimes,d['regimes']):
        report.append(row(reg,*[f'{x:.7f}' for x in v]))
report.extend(['\n## Control results',table('Implementation','Reward','Regimes failed','Pooled failures','Seconds')])
out={}
for name in controls:
    d,sec,peak=receipt(name)
    assert d['reward']==0 and d['key']==scores['dev']['key']
    out[name]=d
    if name in controls[:3]:
        n=sum(v>0 for v in d['regime_failures'])
        assert n and sec and d['failed']
        if name=='strong_competent_baseline':
            nstrong=n
            assert n>=4 and len(d['failed'])>=2
        if name=='r0_winner':
            assert n==8 and d['regime_failures']==[6]*8 and d['failed']==list(range(6))
        report.append(row(name,'0.0',n,', '.join(names[k] for k in d['failed']),f'{sec:.2f}'))
    else:
        assert 'NotImplementedError' in d['error']
        report.append(row(name,'0.0','No callbacks','Unimplemented posterior','—'))
assert 'Detached reconstruction OK' in (a/'results/standalone_bypass.log').read_text()
report.append(table('Pooled loss','Limit','Winner','Strong','Static','Oracle'))
for j,k in enumerate(names):
    report.append(row(k,limits[0][j],*[f"{x['pooled'][j]:.8f}" for x in [out[n] for n in controls[:3]]+[scores['dev']]]))
report.append(table('Regime','Strong baseline exceeded ceilings'))
for reg,vs in zip(regimes,out['strong_competent_baseline']['regimes']):
    report.append(row(reg,', '.join(n for n,x,y in zip(names,vs,limits[1]) if x>y)))
report.append("""
## Cross-checks

The interface gate covers constant black and white cines, a saturated step, divergent futures, exact prefix equality and a replay after another case. The separate cross_check.py run used one subject from each regime and counted 144 calls each to recover, posterior sampling, belief aggregation, pairwise Gaussian comparison, entropy, selection and projection, with 152 buffer shifts including calibration. A second implementation allowed truncated and overlapping reference neighborhoods and computed all six losses with separate reductions. Agreement was within 7 × 10⁻¹⁶. See cross_check.log.

Changing the refresh weight alone on those same eight subjects gives the following sensitivity check. Each row uses the same perception algorithm.
""")
report.append(table('Acquisition preference',*names))
for l in (a/'cross_check.log').read_text().splitlines()[-3:]:
    report.append(row(*l.split()))
report.append('\nThe controls and scoring code are private. The public handoff contains the interface summary and file hashes only.')
(a/'A-REPORT.md').write_text('\n'.join(report)+'\n')
status=load('round0/A-STATUS.json')
status.update(round=1,wrong_controls_failed=5,strong_baseline_failed_regimes=nstrong,
              r0_winner_reward=0.,r0_archive_replay_reward=1.,oracle_dev_reward=1.,oracle_fresh_reward=1.,
              deterministic_repeats_per_seed=2,binding_margin_pct=[round(min(binding),4),round(max(binding),4)],
              all_regime_margin_pct=[round(min(other),4),round(max(other),4)],
              runtime_headroom=round(600/max(times),3),real_system_mechanisms=[
                'Causal polar B-mode cine acquisition with a 12-pulse and four-reference budget',
                'Joint deformable tissue tracking and receiver calibration under transient artifacts',
                'Reference-only exact projection and uncertainty for both fast and unsampled pixels',
                'Entropy feedback, interface coverage and rolling sector refresh'])
if '--publish' in sys.argv:
    (a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
print(json.dumps(status,indent=2))
