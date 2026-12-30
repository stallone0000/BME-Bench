"""Reproduce the Role A sign-off from Docker receipts."""
from pathlib import Path
import json,hashlib,re,subprocess,sys
root = Path(__file__).resolve().parent
task = root.parents[1]/'tasks'/root.name
r = root/'results-r1'
def read(name):
    return json.loads((r/(name+'.json')).read_text())
def rows(d):
    return [d['metrics']['pooled'],*d['metrics']['regimes'].values()]
def failed(d):
    return sum(v['fail']>0 for k,v in d['families'].items() if k.startswith('regime_'))
def pct(m):
    return 100*(1-m['value']/m['limit'])
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

subprocess.run([sys.executable,str(root/'recover.py')],check=True)
manifest = (root/'PUBLIC-HANDOFF.md').read_text().split('```text\n')[1].split('```')[0]
for line in manifest.splitlines():
    sha,path = line.split('  ')
    assert sha==digest(task/path)
# Compare public numeric ceilings to the limits applied in the receipts.
table = [line for line in (task/'environment/CONTRACT.md').read_text().splitlines()
         if line.startswith('| ') and line.split('|')[1].strip()!='Loss']
limits = [[float(x) for x in line.split('|')[3:6]] for line in table]
assert len(limits)==5
for i,row in enumerate(rows(read('dev1'))):
    group=0 if i==0 else (1 if i in (1,4,5) else 2)
    assert [m['limit'] for m in row.values()]==[l[group] for l in limits]
all_runs = [read(x) for x in ('dev1','dev2','fresh1','fresh2')]
dev, dev2, val, val2 = all_runs
assert dev['metrics']==dev2['metrics'] and val['metrics']==val2['metrics']
assert dev['metrics']!=val['metrics']
assert all(d['reward']==1 and d['counts']['pass']==42 for d in all_runs)
margins = [pct(m) for d in (dev,val) for row in rows(d) for m in row.values()]
assert len(margins)==70 and min(margins)>=15 and max(margins)<=24
runtime = max(d['timing']['total_sec'] for d in all_runs)
rss = max(d['memory']['peak_child_rss_kib'] for d in all_runs)/1024
assert runtime*4<=600 and max(d['timing']['candidate_eval_sec'] for d in all_runs)*4<=510
oracle = []
for name in dev['metrics']['pooled']:
    def cell(d):
        stat = d['metrics']['pooled'][name]
        band = [pct(row[name]) for row in rows(d)[1:]]
        return f"{stat['value']:.7f} ({pct(stat):.2f}%) | {min(band):.2f}–{max(band):.2f}%"
    oracle.append(f"| {name} | {cell(dev)} | {cell(val)} |")
print(runtime, rss, min(margins),max(margins))
if '--oracle' in sys.argv:
    print(*oracle,sep='\n')
    sys.exit(0)

controls = ('r0_winner','strong_competent_baseline','decoupled_or_static',
            'standalone_bypass','nop','coverage_only','split_only')
lines = []
for key in controls:
    d=read(key)
    assert d['reward']==0 and d['counts']['total']==42
    assert all(c['passed'] for c in d['cases'][:4])
    if d['metrics']:
        bad = ', '.join(f"{k} {m['value']:.6f}" for k,m in rows(d)[0].items() if m['value']>m['limit'])
        reg = str(failed(d))
    else:
        assert key=='r0_winner' and any('timed out' in c['detail'] for c in d['cases'])
        reg='unscored'
        bad='510 s driver timeout. See independent numerical certificate below.'
    lines.append(f"| {key} | 0.0 | {d['counts']['pass']}/42 | {reg} | {bad} |")
assert failed(read('strong_competent_baseline'))>=4
assert read('standalone_bypass')['metrics']==read('nop')['metrics']
witness = (r/'witness.log').read_text()
assert 'budget violations 72 of 72' in witness
bounds = [(k,float(b),float(l)) for k,b,l in re.findall(r'(\w+) RMS lower bound ([\d.]+) full limit ([\d.]+)',witness)]
assert len(bounds)==5 and sum(b>l for k,b,l in bounds)>=3
for k,b,l in bounds:
    assert l==dev['metrics']['pooled'][k]['limit']
audit=(r/'audit.log').read_text()
assert '72/72' in audit

header=(root/'report-intro.md').read_text()
report=header+f"""
## Docker results

Each of the four oracle runs passed 42/42. Development used seed 176503981. Validation used seed {(root/'unseen.seed').read_text().strip()}, drawn after the limits and solution were fixed. Only the master seed changed in a temporary copy of the tests. Validation tests new draws from the same families. All metric dictionaries matched exactly on repetition within seed. Headroom equals 100 × (1 − loss / limit). Over all 70 comparisons it ranged from {min(margins):.2f}% to {max(margins):.2f}%.

| Axis | Dev pooled (margin) | Dev six margins | Validation pooled (margin) | Validation six margins |
|---|---:|---:|---:|---:|
{chr(10).join(oracle)}

Full verifier times in dev1, dev2, fresh1 and fresh2 order were {', '.join(str(d['timing']['total_sec']) for d in all_runs)} s. Worst time gives {600/runtime:.2f}× overall headroom. Peak child RSS was {rss:.1f} MiB against 3072 MiB. Each corresponding .log ends with the cgroup memory peak in bytes. Independent audit output follows.

```text
{audit.strip()}
```

| Control | Reward | Passed | Regimes failing metrics | Pooled failures or batch disposition |
|---|---:|---:|---:|---|
{chr(10).join(lines)}

## Numerical certificate for the archived winner

The private witness takes the first 12 shuffled windows from each family, preserving their order. It uses the exact recovered hooks, the submitted driver, full development dataset and the final metric functions. Because every contribution is nonnegative, summing over just these 72 windows and dividing by **864** before taking the square root gives rigorous lower bounds on full-batch RMS. Even granting perfect performance on the other 792 windows, three losses exceed their limits. This conclusion survives removal of the restart cap and all runtime checks. The restart constraint independently fails on every witness window.

```text
{witness[witness.index('budget violations'):].strip()}
```

## Reproduction

Run from the private authoring directory. The runner builds only the round image, uses disposable named containers with two CPUs and all four thread settings at two, no network, 4 GiB container memory, read-only mounts and cleanup traps. The smoke test runs before grading. The solution limits its own BLAS parallelism to one within that allocation.

```bash
python3 recover.py
./recheck.sh audit witness r0_winner strong_competent_baseline decoupled_or_static standalone_bypass nop coverage_only split_only dev1 dev2 fresh1 fresh2
python3 report.py
docker rmi -f bmebench-a-{root.name}:r1 || true
```

The active grading evidence is in results-r1. Earlier calibration, including a stopped preliminary replay with obsolete scoring, is excluded. The original B and C reports describe Round 0. This is a Role A rehearsal, pending independent Round 1 review.
"""
(root/'A-REPORT.md').write_text(report)
status=json.loads((root/'r0/A-STATUS.json').read_text())
status.update(round=1,status='ready_for_b',wrong_controls_failed=len(controls),
    strong_baseline_failed_regimes=failed(read('strong_competent_baseline')),
    oracle_rewards=[d['reward'] for d in all_runs],r0_winner_reward=0.,
    margin_percent=[round(min(margins),3),round(max(margins),3)],
    runtime_headroom=round(600/runtime,2),oracle_max_seconds=runtime,
    verification='results-r1',real_system_mechanisms=[
    'Reversible helix-pair kinetics under a latent restraint and partial directional logging',
    'Released first-passage inference from selectively retained pairs',
    'Restart stock limits, achievable split regret and reactive coverage'])
(root/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
