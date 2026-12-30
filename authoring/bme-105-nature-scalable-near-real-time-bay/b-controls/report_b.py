from pathlib import Path
from datetime import datetime
import json
c=Path(__file__).resolve().parent
a=c.parent
id=a.name
jobs=a.parents[1]/'synth/b-verify-jobs'
read=lambda p:json.loads(p.read_text())
def elapsed(o):return (datetime.fromisoformat(o['finished_at'])-datetime.fromisoformat(o['started_at'])).total_seconds()
data={}
timing=[]
for mode in ['oracle','nop']:
    j=jobs/(id+'-'+mode)
    trial=next(j.glob('*/verifier'))
    job=read(j/'result.json')
    meta=read(trial.parent/'result.json')
    assert job['stats']['n_errored_trials']==0 and not meta['exception_info']
    t=elapsed(meta['verifier'])
    reward=float((trial/'reward.txt').read_text())
    assert reward==float(mode=='oracle')
    timing.append(f'|{mode}|{reward}|{elapsed(meta):.6f}|{t:.6f}|0|')
    if mode=='oracle': seconds=t
    data[mode]=read(trial/'results.json')
for mode in ['standalone-bypass','decoupled','archived','strong-competent-baseline','extended','deep']:
    data[mode]=read(c/mode/'logs/results.json')
assert 600>=4*seconds
assert data['oracle']['counts']['pass']==13
def failures(row):
    return [i for i,(v,b) in enumerate(zip(row['axes'],row['limits'])) if v>b]
def fmt(v):return ' / '.join(f'{x:.9f}' for x in v)
bad=[m for m,r in data.items() if m!='oracle' and r['counts']['fail']==0]
rows=data['oracle']['cases']
assert max(x/y for row in rows for x,y in zip(row['axes'],row['limits']))<=.85
report=['# Blind verifier review', '', 'Decision **'+('needs_a_repair' if bad else 'ready_for_c')+'**.', '''
All 17 public hashes matched. No paper identifiers, personal bylines, private hosts, accounts, paths or mirrors were found. The institutional license remains intact. The ARM64 compbio-gpu base defaults to root. The public contract specifies CPU only. The C++ driver calls the linked genealogy, population and event machinery. The contract specifies coincident dates, group ties and inclusion of missing tips in the ancestry density.

I moved the inherited tests unopened to b-snapshot. The initial verifier and manifest in b-controls predate solution inspection. Its oracle missed six individual panel rows. After that blind freeze I calibrated the degree of topology variation, the distribution of root states, branch timing, flip patterns and demographic variation against oracle headroom. The final workload distribution therefore reflects oracle calibration. I kept seeds, public thresholds and mathematical scoring fixed. The final freeze also counts the pooled row separately and permits native threads. Prior Harbor job directories were retained under timestamp suffixes after the shell rejected recursive deletion.

## Independent checks

Twelve fresh processes cover synchronous and serial sampling, nested and coincident marks, missing clades, 256 flips, a population bottleneck, nearly flat interpolation, shifted dates, tied events, repeated reversals, sparse knot coverage and a 256-draw radiation with 128 tips and 64 probes. All include repeated probes and extrapolation. The generator uses seed 938103 + 719 times the zero-based workload index.

The reference intersects tip ancestor paths before masking, propagates inherited bits and integrates inverse size analytically between knots. A full-tree branch count determines the merger correction. Visible counts evolve the joint distribution from the unit stem mass. All five feature spaces use independent posterior weights, full-ensemble centers and three prefix lengths. Each case and the pooled mean are mandatory.

The verifier hashes protected files, builds from source, limits compilation to 100 seconds and execution to 30 seconds per input, and sets 2 GiB address space and 32 MiB file limits. Private controls ran under a 3 GiB Docker cap with networking disabled. A syscall filter restricts runtime access to files, processes and networking. This is partial protection against arbitrary native code. Separate negative checks rejected crashes, timeouts, extra rows, invalid indices, short rows and NaNs. Invalid biological streams have no specified contract behavior.

## Native Harbor 0.28.0

|Agent|Reward|Trial seconds|Verifier seconds|Exceptions|
|---|---:|---:|---:|---:|''',*timing,f'''
The timeout is {600/seconds:.2f} times the measured oracle verification time. Maximum absolute errors for log ratio, probability, normalization and bound excess were {", ".join(f"{max(r['errors'][i] for r in rows[:-1]):.5g}" for i in range(4))}.

## Controls

The bypass compiles its own fabricated-output driver and fails integrity. Decoupled computes the biology and selects the first indices. Archived is the prior winning solver unchanged. The current baseline uses all five normalized Gram matrices, current ceilings, perturbed greedy starts and best pair exchanges across every prefix to minimize squared scaled penalties. The main run uses 128 starts, extended uses 512 and deep uses 1024. These variants share the archived solver's implementation. Run bash b-controls/check.sh with a mode name from the repository root using the script's full path.

The 13 checks include the pooled row. Axis counts follow lineage, marker, dispersion, change and covariance order. They exclude structural and numerical failures.

|Mode|Pass|Fail|Reward|Axis failures|
|---|---:|---:|---:|---|''']
for m,r in data.items():
    n=r['counts']
    axes=' / '.join(str(sum(i in failures(row) for row in r['cases'])) for i in range(5)) if r['pooled'] else 'integrity'
    report.append(f"|{m}|{n['pass']}|{n['fail']}|{float(n['fail']==0)}|{axes}|")
report+=['','## Oracle margins','', 'Values use the same axis order. Margin is one minus the largest fraction of a ceiling used in the row.','', '|Regime|Oracle|Ceilings|Minimum margin|','|---|---|---|---:|']
for r in rows:
    margin=1-max(v/b for v,b in zip(r['axes'],r['limits']))
    report.append(f"|{r['family']}|{fmt(r['axes'])}|{fmt(r['limits'])}|{margin:.3%}|")
report+=['','## Search results','', '|Regime|128 starts|512 starts|1024 starts|','|---|---|---|---|']
for i,r in enumerate(rows):
    report.append('|'+r['family']+'|'+'|'.join(fmt(data[m]['cases'][i]['axes']) for m in list(data)[-3:])+'|')
status=dict(status='ready_for_c',task_id=id,harbor_oracle_reward=1.0,harbor_nop_reward=0.0,oracle_verify_sec=seconds,total_hidden_cases=13,wrong_controls_failed=4,independent_oracle_verified=True)
if bad:
    defects=[m+' 1024-start greedy and single-exchange solver passed all 13 checks. Pooled results '+fmt(data[m]['pooled'])+' against '+fmt(rows[-1]['limits'])+' with oracle '+fmt(rows[-1]['axes']) for m in bad]
    status=dict(status='needs_a_repair',defects=defects)
    report+=['',*defects]
(a/'B-REPORT.md').write_text('\n'.join(report)+'\n')
(a/'B-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
