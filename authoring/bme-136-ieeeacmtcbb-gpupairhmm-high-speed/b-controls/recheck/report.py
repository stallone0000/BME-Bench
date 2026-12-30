from pathlib import Path
import json,datetime
b=Path(__file__).resolve().parent
a=b.parent.parent
def read(p):return json.loads(p.read_text())
def harbor(agent):
    job=Path('synth/b-verify-jobs')/(a.name+'-'+agent)
    trial=next(job.glob('*/result.json'))
    d=read(trial)
    assert d['exception_info'] is None and read(job/'result.json')['stats']['n_errored_trials']==0
    v=d['verifier']
    t=[datetime.datetime.fromisoformat(v[k].replace('Z','+00:00')) for k in ['started_at','finished_at']]
    return trial.parent/'verifier',(t[1]-t[0]).total_seconds()
o,to=harbor('oracle')
n,tn=harbor('nop')
paths={'Oracle':o,'Nop':n,'Standalone bypass':b/'bypass','Midpoint':b/'static','Competent':b/'independent','Competent with oracle kernels':b/'strong'}
results={k:read(v/'results.json') for k,v in paths.items()}
O=results['Oracle']['families']
C=results['Competent']['families']
assert results['Competent']['counts']['pass']==125
out=[f"""# Role B independent verification

**Needs repair.** A complete classical planner and separately implemented CUDA engine scored 1.0. It passed all 60 numerical panels and all 65 resource checks. Three of four required negative controls failed. The frozen suite does not discriminate sufficiently. The public contract and repaired oracle both passed review.

## Blind review and verifier

All 14 public hashes matched. The authorized ARM64 compbio GPU image retains root. No identifying publication or local infrastructure leaks were found. After freezing the new tests I confirmed that sequence conversion, warp PSSM construction and layout templates correspond to the upstream source snapshot. The previous verifier was moved aside unread. The SHA-256 manifest is in b-controls/freeze.sha256.

The verifier checks fixed source bytes, copies five regular source files, rebuilds with nvcc and runs a fresh engine under an unprivileged UID. The fixed driver converts sequences, launches both directions and joins on the GB10. The CPU audit uses column DP with two moments, a backward sweep separating mandatory first horizontal or diagonal motion from optional vertical motion, and unsplit forward evaluation for every answer. It checks all nonpadding fields, sign, finiteness, binary framing and legal cuts. Inputs are valid by contract. The bypass control compiles and runs independently before fixed-source rejection. Source checks and launch preservation are defenses against ordinary bypasses. Arbitrary hostile native code remains outside that protection.

Each regime contains five panels seeded by 734113 + 101k + j. The workloads cover minimal dimensions, warp boundaries, N-rich inputs, high-confidence mismatch, burst and asymmetric gap costs, tandem repeats, duplicates, near-full reads, GC bias, quality drift and maximum panel size. Metrics use read or base weights from the contract and exact cross multiplication. Each panel and budget is mandatory.

## Native Harbor 0.28.0 and controls

Oracle verification took {to:.6f} s and nop took {tn:.6f} s. Both jobs completed with zero exceptions. The 600 s timeout is {600/to:.2f} times oracle verification. Logs are in synth/b-verify-jobs/{a.name}-{{oracle,nop}}. Manual controls ran offline with a 3 GiB memory limit. Peak figures are container cgroup measurements. GB10 does not report separate VRAM totals through nvidia-smi. The fixed driver uses at most 2,560 boundary records of 6,160 bytes per panel plus under 1 MiB of other explicit device buffers. The cgroup measurement alone cannot prove a combined GPU and CPU cap for arbitrary submissions.

|Run|Pass|Fail|Reward|Peak bytes|
|---|---:|---:|---:|---:|"""]
for k,p in paths.items():
 d=results[k];c=d['counts']
 peak=d['families'].get('cgroup_peak_bytes') or (p/'peak').read_text().strip()
 out.append(f"|{k}|{c['pass']}|{c['fail']}|{(p/'reward.txt').read_text().strip()}|{peak}|")
out.append("""
The bypass failed before panel evaluation. Midpoint uses the correct device recurrence and a fixed half cut. The competent planner prices each literal fragment by length plus 120 divided by its frequency, tries five skew penalties, performs shuffled single-candidate coordinate descent, and selects by storage, work, skew and block idle cost. Its device implementation uses four boundary messages and a serial lane-zero join. The initial device draft lost terminal insertions and failed 55 panels. I consulted the oracle recurrence after that failure and corrected the vertical closure in the private control. Its planner, forward messages and join are independently written. The run with oracle kernels isolates the planner.

## Oracle and competent baseline

Headroom is the unused fraction of the inclusive ceiling. Numerical rows below report the maximum consumed fraction of the allowed error across all panels.

|Scope|Metric|Oracle|Competent|Ceiling|Oracle headroom|
|---|---|---:|---:|---:|---:|""")
def row(scope,key,x,y,cap):
 out.append(f'|{scope}|{key}|{x}|{y}|{cap}|{100*(1-x/cap):.4f}%|')
for scope in ['pooled']+[s for s in O if isinstance(O[s],dict) and s!='pooled']:
 for key,x in O[scope].items():
  cap=next(z['limit'] for z in results['Oracle']['cases'] if z['name']==scope+'/'+key)
  row(scope,key,x,C[scope][key],cap)
for key in ['left','right','log10p','mean']:
 def worst(k):return max(z['tolerance_fraction'][key] for z in results[k]['cases'] if 'tolerance_fraction' in z)
 row('Numerical',key,worst('Oracle'),worst('Competent'),1)
out.append(f"""
## Reproduction and repair

From the benchmark root run the following commands. The independent control uses only its own three source regions. Its pooled W is {C['pooled']['W']} against 0.00605. Even its wildcard W is {C['wildcard']['W']} against 0.00630.

```bash
id={a.name}
docker build -t bmebench-b-$id:verify tasks/$id/environment
bash authoring/$id/b-controls/recheck/independent.sh
bash authoring/$id/b-controls/recheck/run.sh
docker rmi -f bmebench-b-$id:verify || true
```

The generator's regular panels have 24 fragments per side in six equal-length quartets and 160 edges. With six or more uses per original fragment before duplicate replacement, local frequency pricing usually recovers the planted split directly. Exact quartets make W zero for the oracle. This counterexample establishes a weakness of this frozen distribution. It does not establish that every legal distribution is easy.

For the next pass, calibrate against this control on irregular fragment degrees, several overlapping junction choices, unequal length multiplicities and panels where moving individual cuts loses reuse. Require two independent failures and recheck at least 15% oracle margin before release. Preserve the public mathematical rules or document any new constraints explicitly. No numbered prior-round winning submission was identified in the handoff.
""")
(a/'B-REPORT.md').write_text('\n'.join(out))
