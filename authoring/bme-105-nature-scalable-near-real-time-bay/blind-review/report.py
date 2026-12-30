from pathlib import Path
from datetime import datetime
import json
a=Path(__file__).resolve().parents[1]
root=a.parents[1]
base=a/'b-controls/blind'
def read(p): return json.loads(p.read_text())
def sec(x): return (datetime.fromisoformat(x['finished_at'].replace('Z','+00:00'))-datetime.fromisoformat(x['started_at'].replace('Z','+00:00'))).total_seconds()
lines=['''# Blind review of progressive posterior display

**Disposition — needs_a_repair.** Weighted k-medoids with bounded quadratic weight fitting scored 1.0 on all 13 mandatory checks. The independently generated suite does not discriminate reliably. Each case has only three or four distinct dated tree and marker histories, fewer than the first cache can hold. Within each history the revised log sizes vary by a common offset. This makes the posterior easy to represent with medoids. The public ranges allow this structure. These results establish a problem with the frozen suite and do not establish that every valid ensemble is easy. Recalibration should include more independent topology, visibility, path and demographic changes while checking feasibility at the first cache size.

## Independence and integration

All 17 public hashes matched. No identifying paper, account, host, internal path or mirror references were found. The institutional license was preserved. The authorized compbio-gpu ARM64 base ran as UID 0. The task specifies CPU execution with no GPU. The driver uses the real tree traversal, demographic integrals and generic event sweep. The prior tests were moved unread to blind-review/original. The five files in blind-review/freeze were hashed before solution inspection and retained through the runs.

The verifier compiles fresh sources as an unprivileged user, checks the immutable driver, headers and engine hashes, and runs one process per ensemble. A preinitialization filter restricts file opening, subprocesses and networking. The process limits are 2 GiB address space, 32 MiB output, 100 s compilation and 30 s per case. No cached workspace results are read. Private negative tests caught a nonzero exit and a timeout and rejected extra output, bad weights, duplicate IDs, truncated rows and nonfinite values. Malformed input has no specified response, so only valid inputs are scored.

## Hidden cases

Two deterministic ensembles per family use seeds 387471 through 387482. Each family carries 2/13 of the check count and the pooled check carries 1/13. Reward requires every check. All cases include overlapping labels, tied marks, repeated probes, both population types, missing tips and equal source and target curves for the first draw.

| Family | Draws | Tips | Main stress |
|---|---:|---:|---|
| Serial |128|48|Staggered sampling, two knots, smallest cache|
| Bottleneck |154|64|Twelve alternating population knots|
| Censored |183|83|Missing marked clade and extensive tip dropout|
| Homoplasy |217|96|Recurrent switches including a 256-flip branch|
| Synchronous |224|108|Coincident mergers, simultaneous tips and full-tree group|
| Extrapolation |256|128|64 probes including both time bounds|

The independent reference builds descendant bit masks, assigns the first matching ancestor, propagates missingness and marker states, and integrates the visible count vector across knots, switches and probes. It computes the density ratio directly from merger rates and pair exposure using all branches. Scoring uses the reference posterior for all five feature means and variances. It checks probability bounds and conservation, finite values, shape, uniqueness and every prefix weight bound.

## Native Harbor 0.28.0

| Agent | Reward | Passed | Exceptions | Trial s | Verification s | Timeout multiple |
|---|---:|---:|---:|---:|---:|---:|''']
data={}
for agent in ['oracle','nop']:
 job=root/'synth/b-verify-jobs'/(a.name+'-'+agent)
 d=next(job.glob('*/verifier'))
 trial=read(d.parent/'result.json')
 errors=read(job/'result.json')['stats']['n_errored_trials']
 assert not errors and trial['exception_info'] is None
 v=sec(trial['verifier'])
 data[agent]=read(d/'results.json')
 reward=(d/'reward.txt').read_text().strip()
 lines.append(f"|{agent}|{reward}|{data[agent]['counts']['pass']}/13|{errors}|{sec(trial):.6f}|{v:.6f}|{600/v:.2f}×|")
lines.append('''
## Private Docker controls

All controls ran offline with two CPUs and a 3 GiB cgroup cap. Sources, results and run scripts are under b-controls/blind. The deep1024 source matches the prior winning implementation byte for byte in the three editable modules. The strong exchange implementation reuses the existing 1,024-start control. The additional medoid implementation uses its feature construction, greedily minimizes posterior-weighted squared distance to the nearest selected history, refines unlocked slots, and fits each bounded simplex by pairwise coordinate descent.

| Control | Reward | Pass | Fail | Peak MiB | Failed ensemble indices |
|---|---:|---:|---:|---:|---|''')
for name in ['nop','bypass','static','archived','deep1024','strong','medoids']:
 d=base/name/'logs'
 obj=data[name]=read(d/'results.json')
 c=obj['counts']
 assert c['total']==13
 failed=[str(r['index']) for r in obj['cases'][:-1] if not r['pass']]
 lines.append(f"|{name}|{(d/'reward.txt').read_text().strip()}|{c['pass']}|{c['fail']}|{int((d/'peak').read_text())/2**20:.2f}|{', '.join(failed) or 'none'}|")
lines.append('''
The bypass supplies a separately compiled shape-compatible executable and saved output. The static control orders accurate draws by corrected weight. Biology failures prevent pooling. The archived and deep1024 controls use uniform display weights.

## Oracle headroom and passing control

Headroom is 100 × (1 − score / ceiling). Minimum headroom includes all twelve cases and the pooled check. Exact per-case comparisons follow.

| Axis | Oracle pooled | Medoids pooled | Pooled ceiling | Minimum oracle headroom |
|---|---:|---:|---:|---:|''')
o=data['oracle']['cases']
m=data['medoids']['cases']
for j,name in enumerate(['Lineage','Marker','Dispersion','Change','Covariance']):
 low=min(1-r['scores'][j]/r['limits'][j] for r in o)
 lines.append(f"|{name}|{o[-1]['scores'][j]}|{m[-1]['scores'][j]}|{o[-1]['limits'][j]}|{100*low:.6f}%|")
for j,name,limit in [(0,'Log ratio',2e-8),(1,'Probability',2e-9),(2,'Mass',1e-10)]:
 worst=max(r['errors'][j] for r in o[:-1])
 lines.append(f"|{name} (worst absolute error)|{worst}|{max(r['errors'][j] for r in m[:-1])}|{limit}|{100*(1-worst/limit):.6f}%|")
lines.append('''
### Exact vectors in the five-axis table order

Each row gives the case index, oracle, medoids and ceiling.

```text''')
for i,(p,q) in enumerate(zip(o,m)):
 lines.append(f"{i if i<12 else 'pooled'} {p['scores']} {q['scores']} {p['limits']}")
lines.append('```')
cap=a/'blind-review/capped'
assert read(cap/'results.json')['counts']['pass']==13
assert [r['scores'] for r in read(cap/'results.json')['cases']]==[r['scores'] for r in o]
lines.append(f"\nThe additional oracle replay under a 3 GiB Docker cap had a cgroup peak of {int((cap/'peak').read_text())/2**20:.2f} MiB and identical scores on all checks.\n")
(a/'B-REPORT.md').write_text('\n'.join(lines)+'\n')
(a/'B-STATUS.json').write_text(json.dumps({'status':'needs_a_repair','defects':[f"STRONG_BASELINE_PASSED: weighted k-medoids with bounded prefix weight fitting scored 1.0 (13/13). The frozen generator uses just 3-4 tree/path templates per ensemble. Pooled oracle {o[-1]['scores']}, baseline {m[-1]['scores']}, ceilings {o[-1]['limits']}."]},indent=2)+'\n')
