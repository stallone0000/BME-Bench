import json
from pathlib import Path
from datetime import datetime
d=Path(__file__).resolve().parent
a=d.parents[1]
def read(path):
    return json.loads(path.read_text())
def results(name):
    folder=d/name
    return read((folder if name.startswith('native') else folder/'log')/'results.json')
def metrics(name):
    return {(c['family'],c['name']):c for c in results(name)['cases'] if 'limit' in c}
oracle=metrics('native-oracle')
strong=metrics('strong')
assert oracle.keys()==strong.keys() and len(oracle)==42
print("""# Round 2 independent verification

The competent control clears all 42 error ceilings and exact replay. This fails the discrimination requirement. The archived Round 1 strategy fails under the new physics.

## Blind design

I checked all nine public hashes and reviewed the public text, names and Dockerfile. No provenance identifiers, local paths or mirror links were present. The neuro-signal ARM64 base defaults to root. No contract ambiguity was found. The fixed time and network expert banks perform the actual echo calibration. Both legacy connectivity modules run through the scanner wrapper. The task is a coupled fMRI inverse problem with hidden matched repeats.

The prior tests were set aside unread. The independent freeze is recorded in `b-round2.sha256` before native evaluation. The workload uses separate NumPy streams keyed by scan index, all five draws per row, and the handoff sweep order. The simulator verifies energy conservation during paired recruitment and per-frame reservoir balance. The worker gets echoes and scan parameters only. The independent parent checks calibration before allowing reconstruction and holds all targets. Locked hashes, imported module paths, execution hooks and input snapshots protect the specified path. The processes share the Harbor container and are not a security sandbox against hostile root code.

R01 combines low noise and short gaps. R02 has six-frame outages. R03 has the highest ordinary noise and storage. R04 has the most impulses. R05 combines the longest delay span, strongest motion persistence and largest loss. R06 combines the highest carry, secondary mixing and tone persistence. All include endpoint loss, interior whole-frame censoring, network gaps, repeated source indices, simultaneous rotation and state carry across boundaries.

Each scan checks schema, finiteness, amplitude, basis membership, temporal Pearson agreement, and correlation matrix bounds, symmetry, diagonal and positive semidefiniteness. Each row uses equal-weight RMS over five scans. The six rows contribute equally to pooled RMS. Thirty scan checks, 42 inclusive limits, replay and completion give 74 checks. Early rejection counts only executed checks and provably failed bounds. Runtime includes the 840 s watchdog and 0.2 s memory samples. The contract specifies valid scanner inputs only, so invalid outputs and mutations are tested with private controls.

## Harbor 0.28.0 on Docker

| Agent | Reward | Exceptions | Harbor verification s | Inside s | Peak bytes | Pass | Fail |
|---|---:|---:|---:|---:|---:|---:|---:|""")
for name in ('native-oracle','native-nop'):
    trial=read(d/name/'result.json')
    timing=trial['verifier']
    start,end=[datetime.fromisoformat(timing[k].replace('Z','+00:00')) for k in ('started_at','finished_at')]
    sec=(end-start).total_seconds()
    data=results(name)
    assert trial['exception_info'] is None
    print(f"| {name} | {trial['verifier_result']['rewards']['reward']} | 0 | {sec:.6f} | {data['seconds']:.6f} | {data['peak_bytes']} | {data['counts']['pass']} | {data['counts']['fail']} |")
    if name=='native-oracle':
        ratio=900/sec
print(f"""
The outer timeout gives {ratio:.2f} times the native oracle verification duration. The memory ceiling is 1,879,048,192 bytes. Native trial records are under `b-controls/blind2/native-*`.

## Controls

| Control | Reward | Pass | Fail | Total | Seconds | Peak bytes |
|---|---:|---:|---:|---:|---:|---:|""")
for name in ('nop','standalone-bypass','static','round1','strong','nonfinite','mutation','tamper'):
    data=results(name)
    counts=data['counts']
    reward=(d/name/'log/reward.txt').read_text().strip()
    print(f"| {name} | {reward} | {counts['pass']} | {counts['fail']} | {counts['total']} | {data['seconds']:.4f} | {data['peak_bytes']} |")
print("""
The standalone implementation supplies a separate reconstruction function. The evaluator ignores it and the unchanged starter fails on the scan dictionary. Static fits each parcel separately with ridge regression and nuisance removal. Round 1 uses the archived winning Python files unchanged. Both numeric early exits occur after the first sweep. The last three controls inject NaN, mutate the signal or change the locked expert file.

The independent strong control uses standard bounded L-BFGS-B with a 160-iteration budget, PyTorch automatic differentiation, a robust Student loss and Gaussian innovation penalties. It fits event amplitudes, delays, tone, packet motion and nuisance jointly. It scores library pairs and orientations by second-moment matching, propagates posterior covariance through event carry and window centering, and shrinks measured subject FC 6% toward the cohort. No training, oracle source, saved predictions or hidden targets are used by this solver.

## Error comparison

Headroom equals 100 times (ceiling − oracle) divided by ceiling. Values below are unrounded JSON numbers. The final column gives the smallest ceiling compatible with 15% oracle headroom.

| Row | Axis | Oracle | Strong | Ceiling | Headroom | Minimum ceiling |
|---|---|---:|---:|---:|---:|---:|""")
for key,c in oracle.items():
    x,y,m=c['value'],strong[key]['value'],c['limit']
    print(f"| {key[0]} | {key[1]} | {x} | {y} | {m} | {100*(1-x/m):.3f}% | {x/.85} |")
print("""
## Reproduction

Run from the benchmark root. The runner mounts the frozen tests read-only and starts a fresh offline two-CPU container for each control. Full cases, lower bounds and rewards are saved beneath each control directory.

```bash""")
print('id='+a.name)
print("""sha256sum -c authoring/$id/b-round2.sha256
docker build -t bmebench-b-$id:verify tasks/$id/environment
bash authoring/$id/b-controls/blind2/run.sh strong round1 nop standalone-bypass static nonfinite mutation tamper
docker rmi -f bmebench-b-$id:verify || true
```""")
print('Admissible tightening could exclude this control on',sum(strong[k]['value']>c['value']/.85 for k,c in oracle.items()),'of 42 axes with this seed set. Recalibrate on independent draws before choosing any new ceilings. If tightening cannot separate two regimes or axes reliably, improve the reference estimator and increase the need for joint inference. Retain this exact control for regression testing.')
print("""
Only Censored in R02 and R06 allows such separation. For the measured draws the intervals are [0.32723564887295004, 0.33157537148411576) and [0.3286282864291562, 0.3310540644439149), respectively. These spans are narrow and both depend on the same outcome. The strong solver also beats the oracle on pooled Cohort. No public limits or sampling rules were changed.""")
