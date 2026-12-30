from pathlib import Path
import json,datetime,ast
b=Path(__file__).resolve().parent
a=b.parents[1]
t=a.parents[1]/'tasks'/a.name
def read(k,f='results.json'):
    return json.loads((b/'results'/k/f).read_text())
def reward(k):
    return (b/'results'/k/'reward.txt').read_text().strip()
def rows(k):
    return [c for c in read(k)['cases'] if 'values' in c]
def stats(k,q,m):
    r=rows(k)
    return max(c['values'][m] for c in r[(q-1)*6:q*6]) if q else sum(c['values'][m] for c in r)/24
caps=ast.literal_eval((t/'tests/trains.py').read_text().split('limits = np.array(')[1].split(') / 1e5')[0])
print("""# Role B · Round 1 verification

**Needs Role A repair.** Native Harbor returned 0.0 for the oracle. Both failed scans exceed every per-train ceiling and together break all five pooled limits. The strong reconstruction and archived winner pass those two scans. Keep the scans and thresholds fixed during repair.

## Blind design and public checks

All 11 handoff hashes matched. No identifying research or local infrastructure strings were found in public material. The Apache attribution and license URLs remain. The image uses bmebench-base-imaging-gpu:arm64 with root as default. The contract, metadata and handoff specify CPU and zero GPUs. This is an integrated multi-coil MR inversion task using the supplied patch lift, truncated SVD, overlap fold, weighted predictor/corrector and modulated data-consistency loop.

The initial verifier was written and hashed before opening the solution. The first run stalled during timed pipe input. The final freeze changes only grade.py to use seekable anonymous files and bounded reads. See b-controls/blind-r1/freeze{,2}.sha256. Both reported native trials and all reported controls use the corrected version. No generator, scores or thresholds changed.

The 24 equally weighted trains cross staggered diagonal shots, periodic lines, decreasing variable density and random bursts with thin rims, fat reversal, focal 120/s decay, wrapped phase, mixed edges and bounded opposing drift. Seeds are 865314 + zero-based index in protocol-major order. I chose 16×20 through 26×24 grids, 5–7 coils, 2–9 shots, main component noise 0.00044–0.00073 and navigator noise 0.00048–0.00085. The contract does not prescribe noise or coverage distributions. Physical checks in physical.py verified Parseval energy, affine drift, reference size, sensitivity normalization, absent samples and truth scores for all 24. No malformed scanner inputs are required.

The root grader checks fixed hashes and editable prefixes, stages only four files read-only, withholds truth and launches fresh unprivileged interpreters. It checks 4 projections and 600 calls per extension and reverse mean, numeric arrays, fixed function identities, byte length, finite conversion, replay of index 17, sampled cgroup working set and peak RSS. The engine enforces shape, bounds and zero reference. These checks detect ordinary bypasses but are not a security boundary against arbitrary in-process Python tampering. Full runs have 24 train checks, five means, integrity, replay and resources. Early failures count only attempted checks.

## Harbor 0.28.0

| Agent | Reward | Harbor verifier s | Inner s | Timeout / verifier | Exceptions | Peak RSS bytes | Peak working bytes |
|---|---:|---:|---:|---:|---:|---:|---:|""")
for k in ['oracle','nop']:
    trial=read(k,'trial.json')
    assert trial['exception_info'] is None and trial['verifier_result']['rewards']['reward']==float(reward(k))
    v=trial['verifier']
    s=(datetime.datetime.fromisoformat(v['finished_at'])-datetime.datetime.fromisoformat(v['started_at'])).total_seconds()
    r=read(k)
    print(f"| {k} | {reward(k)} | {s:.6f} | {r['seconds']:.6f} | {600/s:.2f}× | 0 | {r['rss_bytes']} | {r['working_bytes']} |")
print("""
## Discrimination

| Run | Reward | Checks passed | Failed | Trains passed | Failed indices and axes |
|---|---:|---:|---:|---:|---|""")
for k in ['oracle','nop','standalone','static','strong','support','archived','crash','malformed','nonfinite']:
    r=read(k)['counts']
    rr=rows(k)
    failures=', '.join(str(i)+' '+('/'.join(c['failed']) if len(c['failed'])<5 else 'all') for i,c in enumerate(rr) if not c['pass'])
    if len(failures)>180: failures='All 24'
    print(f"| {k} | {reward(k)} | {r['pass']}/{r['total']} | {r['fail']} | {sum(c['pass'] for c in rr)}/{len(rr)} | {failures or 'Rejected before scoring'} |")
print("""
Standalone compiles a replacement zero-filled decoder. Static estimates only shot phase. Strong fits bounded affine trajectories by weighted nonlinear navigator regression and reconstructs each echo by iteratively reweighted conjugate-gradient SENSE with support regularization. Support is a second version with stronger air suppression and one extra solve. Archived uses the unmodified Round 0 winning files from a-controls/r0_winner. The last three probes raise an exception, return a wrong shape or return NaNs.

## Exact limits and measurements

Headroom is 100 × (1 − oracle / limit). The required minimum is 15%. Rows after the mean use independent maxima per column.

| Group | Axis | Oracle | Strong | Support | Archived | Ceiling | Headroom |
|---|---|---:|---:|---:|---:|---:|---:|""")
for q,label in enumerate(['Mean','Staggered','Periodic','Late','Bursts']):
    for j,m in enumerate(rows('oracle')[0]['values']):
        cap=caps[q][j]/1e5
        vals=[stats(k,q,m) for k in ('oracle','strong','support','archived')]
        print('|',label,'|',m,'|',' | '.join(map(str,vals)),'|',cap,'|',f'{100*(1-vals[0]/cap):.2f}% |')
print("""
## Reproducible counterexample

Indices 3 and 9 use seeds 865317 and 865323, 24×22, seven coils, six shots, and a smooth sinusoidal field of amplitude 146 Hz within the 150 Hz bound. The separate diagnostic preserves the same RNG draws, anatomy, sampling and noise, changing only field amplitude. The 146 Hz replay reproduces both native errors. Both pass at 78 Hz.

| Hz | Index | Solver | Detail | Unseen | Decay | Calibration | Inlier |
|---:|---:|---|---:|---:|---:|---:|---:|""")
for line in (b/'diagnosis.log').read_text().splitlines():
    hz,i,*vals=line.split()
    print('|',hz,'|',i,'| oracle |',' | '.join(vals),'|')
    if hz=='146': print('|',hz,'|',i,'| strong |',' | '.join(map(str,rows('strong')[int(i)]['values'].values())),'|')
print("""
Inspect Chemical.initial and resolve_turn. A single global relative wrap cannot correct spatially inconsistent endpoint wraps. Compare alternative phase initializations against measured inlier residuals, and retain a robust independent reconstruction when the coupled fit diverges. The field ablation establishes sensitivity to field amplitude. It does not isolate which routine caused divergence. Recheck all 25 limits and controls after repair.

From the repository root, reproduce with the following commands. The native script replaces the two named job directories. Trial JSON and raw results are preserved under b-controls/blind-r1/results.

```bash
id=bme-131-physicsinmed-dp-mdm-detail-preserv
b=authoring/$id/b-controls/blind-r1
sha256sum -c "$b/freeze2.sha256"
docker build -t bmebench-b-$id:verify tasks/$id/environment
bash "$b/diagnose.sh"
for c in standalone static strong support archived crash malformed nonfinite
do
    bash "$b/run.sh" "$c"
done
docker rmi -f bmebench-b-$id:verify || true
bash "$b/native.sh"
```
""")
