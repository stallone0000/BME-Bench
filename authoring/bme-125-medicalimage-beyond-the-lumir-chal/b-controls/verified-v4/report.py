import json
from pathlib import Path
from datetime import datetime
b=Path(__file__).resolve().parent
a=b.parents[1]
task=a.name
runs={}
table=[]
def row(*xs):
    return '| '+' | '.join(map(str,xs))+' |'
for c in ['oracle','nop','bypass','static','strong','archived','prior','malformed']:
    duration='—'
    exceptions='—'
    if c in ['oracle','nop']:
        job=Path('synth/b-verify-jobs')/(task+'-'+c)
        trial=next(job.glob('*/result.json'))
        trial_data=json.loads(trial.read_text())
        v=trial_data['verifier']
        start,end=[datetime.fromisoformat(v[k].replace('Z','+00:00')) for k in ['started_at','finished_at']]
        duration=(end-start).total_seconds()
        exceptions=int(trial_data['exception_info'] is not None)
        assert not exceptions
        p=trial.parent/'verifier'
        if c=='oracle': seconds=duration
    else: p=b/(c+'-log')
    reward=float((p/'reward.txt').read_text())
    result=json.loads((p/'results.json').read_text())
    runs[c]=result
    counts=result['counts']
    assert reward==0
    table.append(row(c,counts['pass'],counts['fail'],counts['total'],reward,duration,exceptions,result['peak_bytes']))
def get(c):
    return [r['errors'] for r in runs[c]['cases'] if 'errors' in r]
o=get('oracle')
h=get('strong')
assert len(o)==len(h)==13
metrics=list(o[0])
def fmt(x): return repr(x)
lines=[]
for scope,limits in [('pool',[.405,.850,.029,.260,.00169,.461]),('worst pair',[.55,1.015,.045,.445,.00243,.635])]:
    for k,lim in zip(metrics,limits):
        def select(seq):
            if scope=='pool':return seq[-1][k],'—'
            return max((d[k],i) for i,d in enumerate(seq[:-1]))
        val,i=select(o)
        base,j=select(h)
        lines.append(row(scope,k,fmt(val),i,fmt(base),j,lim,f'{100*(1-val/lim):.3f}%'))
def join(rows): return '\n'.join(rows)
detail=[]
for i in range(12):
    for c,seq in [('oracle',o),('strong',h)]:
        detail.append(row(i,33819+i,c,*[seq[i][k] for k in metrics]))
(a/'B-REPORT.md').write_text(f"""# Independent registration verification

**Needs Role A repair.** The native oracle received 0.0. It passed the numerical probes and failed all six pooled limits. Pair 0 alone reproduces the rejection. Keep the frozen cases for regression. No ceilings were changed.

## Public surface and execution

All eight handoff digests matched before development. The public surface has no paper title, individual author, venue, paper identifier, upstream URL, host, local account, private path or mirror. The MIT notice retains the organization JHU MedImage Reg, so an organizational provenance clue remains. Retain the required copyright notice. The Dockerfile inherits root from the authorized imaging GPU arm64 base. The public contract specifies CPU, no accelerator, and two cores. The task reserves 4096 MB and the verifier enforces the separate 3 GiB working memory limit. The TOML does not explicitly set allow_internet. The grading code uses no network. Manual replays use disabled networking.

The task exercises real PyTorch SpatialTransformer and VecInt modules for dense 3D registration. No standalone prediction is accepted. The contract gives explicit operator semantics and scoring rules. It leaves the anatomy, motion spectrum and cross-scan acquisition differences open. This limits how far calibration on one phantom generator can generalize. The previous tests were moved outside the task without reading them. The independent suite was hashed before inspecting the solution. During audit I found that small positive Gaussian tails let acquisition noise enter background voxels. The only subsequent verifier change records the pre-artifact moving support and zeros the image outside it after blur, ghosting and focal changes. The first freeze is retained in b-controls/independent-v4/first-freeze. I rehashed the corrected suite and repeated the runs. The audit explicitly checks background zeros. Pair 0 has identical inputs in both versions.

## Frozen design

Three equally mandatory operator cases cover both precisions, independent batches, asymmetric shapes, out-of-bounds vector pulls, both gradients and integration at 0, 3 and 7 steps. A fresh isolated Python process runs as UID 65534 for each probe and each pair. The worker imports workspace modules, calls estimate and integrates both signs. The parent recomputes integration from the returned physical velocity and checks every element. Case 4 runs twice. The parent reads fixed-size numeric output, rejects malformed tensors and monitors cgroup working memory. This sampling can miss short spikes. It is functional verification, not a security sandbox against a hostile root agent.

The twelve pairs use consecutive seeds 33819–33830 and landmark seeds 18891–18902. Each pair contributes 1/12 to each pool, each family 1/6 and each direction half of its pair. All gates are mandatory. The families in order are residual rotation and translation, anisotropic sampling, differential bias, reduced contrast with blur and noise, shifted ghost signal, and focal intensity change. Each family has two tissue contrast patterns. The generator uses smooth stationary physical velocities, independent SciPy integration and 16 bilateral labels. The motion includes Gaussian-smoothed random components with 4.1–4.8 voxel smoothing and 1.28 mm within-mask standard deviation before the pose term. Moving intensities are sampled through the negative map. Foreground edges can have partial volume.

Both directions check 11 determinant stencils throughout the grid interior, including background. Scores use 512 stratified landmarks, reflected surface neighborhoods, nearest label pulls with closed bounds, central log determinants, corrected cycles and physical second differences. Private audit.py verified zero reference errors, positive orientation, agreement with independent central gradients, half ties, out-of-range handling and rejection of collapsed or reflected maps. Across 24 directions the central determinant range was 0.5931560608236894 to 1.678912727959477 and smallest label size was 76. The maximum true-pull to identity MSE ratio was 0.49652225. The minimum reverse-pull ratio was 1.8466492.

## Native Harbor 0.28.0 and offline controls

| Run | Pass | Fail | Executed | Reward | Verify s | Exceptions | Sampled peak bytes |
|---|---:|---:|---:|---:|---:|---:|---:|
{join(table)}

The verifier budget is 600 s. Four times the measured oracle duration is {4*seconds:.6f} s. The runtime guard {'passes' if seconds<=150 else 'fails'} on this shared host. The host had 20 CPUs and substantial concurrent load. Recheck timing under controlled load. Early mandatory interface failures stop further dependent evaluation.

Bypass supplies a separate centroid predictor while leaving the imported estimate at zero. Static estimates a single physical translation from the mask centers. Strong uses symmetric midpoint Demons with locally normalized intensities, foreground masks, centroid initialization, three physical scales, gradient-based residual updates and Gaussian regularization over 40 iterations. Archived replays b-controls/archived. Prior uses the incoming evidence/r3/original.py. Malformed returns two channels after repairing the sampler.

## Error ceilings and headroom

Headroom is 100 × (1 − error / ceiling). Required headroom is at least 15% for every row. Worst pair indices are zero-based and selected separately for each solver.

| Scope | Error | Oracle | Pair | Strong | Pair | Ceiling | Oracle headroom |
|---|---|---:|---:|---:|---:|---:|---:|
{join(lines)}

## Counterexample and repair

Pair 0 uses shape (40, 46, 42), spacing (174/40, 202/46, 174/42) mm, pose plus a smooth deformation, a moving intensity factor of 0.97 with a small spatial bias and additive noise. Reproduce with generate(0) in tests/phantom.py and score(0, fields, truth, labels, spacing) in tests/metrics.py. The table below gives every result before threshold rounding.

| Pair | Seed | Solver | Landmark | Surface | Overlap | Volume | Cycle | Bending |
|---:|---:|---|---:|---:|---:|---:|---:|---:|
{join(detail)}

Inspect the fidelity of the fitted velocity basis at shorter spatial scales and the response of the binary outline feature to interpolated foreground halos. These are diagnostic hypotheses. Compare image residuals, Jacobians and second differences together. Recalibrate on independently generated motions and acquisitions, retaining the discrimination controls. If the intended task depends on a narrower generative prior, state that prior in the public contract and regenerate the handoff before another blind run.

## Replay from the repository root

The control sources, results, audit and this report generator are in authoring/{task}/b-controls/verified-v4. Native trials are in synth/b-verify-jobs/{task}-oracle and the corresponding -nop directory.

```bash
id={task}
b=authoring/$id/b-controls/verified-v4
sha256sum -c "$b/../freeze.sha256"
docker build -t bmebench-b-$id:verify tasks/$id/environment
bash "$b/run.sh" bypass static strong archived prior malformed
docker run --rm --network none --cpus 2 --memory 3g -v "$PWD/tasks/$id/tests:/tests:ro" -v "$PWD/$b:/audit:ro" bmebench-b-$id:verify python3 -B /audit/audit.py
docker rmi -f bmebench-b-$id:verify
source /data/shared/envs/harbor-bench/bin/activate
for agent in oracle nop; do
  env -u http_proxy -u https_proxy -u all_proxy -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY harbor run -e docker -p "$PWD/tasks/$id" -a "$agent" --jobs-dir "$PWD/synth/b-verify-jobs" --job-name "$id-$agent-replay-$(date +%s)"
done
```
""")
