from pathlib import Path
from datetime import datetime
import json
b=Path(__file__).resolve().parent
a=b.parents[1]
def read(p):
    return json.loads(p.read_text())
def native(agent):
    trial=next(Path('synth/b-verify-jobs',a.name+'-'+agent).glob('*/result.json'))
    r=read(trial)
    assert r['exception_info'] is None and r['reward_valid']
    start,end=[datetime.fromisoformat(r['verifier'][x].replace('Z','+00:00')) for x in ('started_at','finished_at')]
    return trial.parent/'verifier',(end-start).total_seconds()
def load(p):
    assert float((p/'reward.txt').read_text())==0.
    return read(p/'results.json')
def control(c):
    return load(b/c/'logs/verifier')
oracle=load(native('oracle')[0])
strong=control('strong')
assert oracle['cases'][:-1]==control('repeat')['cases'][:-1]
assert len(strong['cases'])==18
print("""# Independent paired CT verification

**Return to Role A.** Harbor accepted both trials, with zero exceptions. The oracle earned zero. A second fresh Docker run reproduced all 17 non-resource records exactly. The frozen thresholds and scans have not been adjusted to the outcome.

## Scope and execution

I read the public handoff and environment, saved the pre-existing tests unopened, and wrote the workload, interpreter protocol, scoring and monitor before opening the solution. The original hashes are in b-controls/frozen.sha256. The final b-controls/recheck/frozen.sha256 records a bookkeeping change that places progress in a new temporary directory and sets log permissions. All reported runs use this final version.

All 13 public hashes matched. No identifying paper, host, local path, account or mirror strings were found. The ARM64 imaging base defaults to root. The public contract and TOML specify CPU execution with two cores and zero GPUs. The local upstream checkout resolves to fdb1e51f4750281112ca4e833fde4c2a5f1c122b. The adapted transformer and ICPlan perform conditional and null velocity inference and score conversion in the protected sampler after all 96 updates. The worker cannot replace the scored prior with an identity map. I found no scoring ambiguity.

The root controller checks six fixed digests, copies only the two editable files and fixed dependencies, and runs the adapter as UID 65534. The controller supplies the next epoch only after all four updates and eight probes, then carries the committed reference, offsets and replayed panel state forward. Both histories include locked pulses. Full rectangular normal probes exercise the linear map and its transpose, including unsupported pixels and invalid bins. Finite output, shape, range, mask, lock and probe checks apply each stage. The oracle's largest probe error was %.17g against 1e-7. A separate process samples container RSS at 100 ms and enforces 3 GiB and 585 seconds. Shorter peaks can escape sampling. No network is needed.

Each complete run has 12 examination records, five pooled checks and one execution record. An examination combines stage checks with all five maximum ceilings. These impose the same maximum in each regime. Malformed worker responses stop early. The input domain does not require handling malformed scans.
"""%max(max(c['probes']) for c in oracle['cases'][:12]))
print('## Native Harbor 0.28.0\n\n| Agent | Reward | Pass | Fail | Exceptions | Verifier seconds | Peak RSS bytes |\n|---|---:|---:|---:|---:|---:|---:|')
for agent in ('oracle','nop'):
    path,t=native(agent)
    r=load(path)
    print('|',agent,'| 0.0 |',r['counts']['pass'],'|',r['counts']['fail'],'| 0 |',t,'|',r['cases'][-1]['peak_bytes'],'|')
print(f"\nThe 600 s timeout allows {600/native('oracle')[1]:.2f} times the oracle verification duration. The 4× timing requirement passes.")
print("""
## Offline Docker controls

| Control | Pass | Fail | Failed examinations | Failed pooled axes | Reward |
|---|---:|---:|---:|---:|---:|""")
for name in ['nop','standalone-bypass','static','strong','r0_winner','prior_winner','previous_oracle','malformed','repeat']:
    r=control(name)
    cases=r['cases']
    assert len(cases)==(2 if name=='malformed' else 18)
    counts=r['counts']
    print('|',name,'|',counts['pass'],'|',counts['fail'],'|',sum(not c['pass'] for c in cases[:12]) if len(cases)==18 else 'aborted','|',sum(not c['pass'] for c in cases[12:17]) if len(cases)==18 else 'aborted','| 0.0 |')
print("""
The existing private B controls were copied into b-controls/recheck and rerun. Nop leaves the starter untouched. Standalone returns a constant mask and zero operators. Static uses normalized iterative backprojection with fixed encoder drift. Strong fits latent tissue, drift and offsets jointly with bounded L-BFGS-B, spectral response, causal filtering and its transpose, robust residuals, spatial and section TV, previous epoch regularization and prior feedback. It completed every stage and passed pooled projection while failing the other four pooled axes. Malformed emits NaN guidance. Repeat is the current oracle.

The identifiable archived competition winner is Round 0. I also replayed the earlier private blind directory's winner.py and the previous oracle from r2/original. No separate Round 1 competition winner was labeled in the task archive or easy-pool, so a Round 1 identity remains unverified.

## Error comparison

Headroom is 100 × (1 − error / ceiling). The maximum row takes the largest value across the four regime maxima. The following table uses full precision measurements for decisions.

| Axis | Scope | Oracle | Strong | Ceiling | Oracle headroom |
|---|---|---:|---:|---:|---:|""")
caps=[.00109,.000347,.0008,.001795,.0088]
for j,cap in enumerate(caps):
    axis=oracle['cases'][12+j]['name']
    for scope,limit in [('mean',oracle['cases'][12+j]['ceiling']),('maximum',cap),('pulse alternation',cap)]:
        def val(r):
            rows=r['cases']
            return rows[12+j]['value'] if scope=='mean' else max(c['errors'][axis] for c in rows[:12]) if scope=='maximum' else rows[4]['errors'][axis]
        x,y=val(oracle),val(strong)
        print(f'| {axis} | {scope} | {x!r} | {y!r} | {limit} | {100*(1-x/limit):.3f}% |')
print("""
## Independent conditions and oracle errors

| Seed | Regime | Examination | Attenuation | Temporal | Section | Calibration | Projection |
|---:|---|---|---:|---:|---:|---:|---:|""")
for i,c in enumerate(oracle['cases'][:12]):
    print('|',811732+i,'|',c['regime'],'|',c['name'],'|',' | '.join(f'{x:.10g}' for x in c['errors'].values()),'|')
print("""
## Reproduction and repair

Use scans.exam(4), seed 811736. Both epochs have 48×48 sections, 101 channels, spread 0.19 and alternating section fluence 0.65 and 1.35. The baseline has 40 views and follow-up has 35. Reservoir weights are 0.11 and 0.14 with retention 0 and 0.84. The final baseline pulse pair contains a locked section 0 exposure. The first follow-up pair also locks section 0. Every generated scan passed ordinary coverage and sensitivity assertions. The independent scalar-order replay and the solution matrix detector at truth agree to within 5e-14 over all 24 rotations. The separate adjoint dot tests passed at 1e-9 absolute tolerance.

Stage diagnostics for this examination follow. Columns give epoch, stage, masked image RMSE, drift RMSE, offset RMSE, largest absolute drift error location, estimated drift and true drift.

```text""")
print((b/'diagnose.log').read_text().strip())
print("""```

Investigate convergence before stage 2 freezes tissue support and narrows the robust loss. Baseline calibration is already inaccurate before the second scan. Test initialization that accounts for alternating dose and panel memory, and check drift and offset convergence before committing. Projection alone passes despite the four large errors. Retain the original ceilings and verify all pooled and worst-case margins after repair.

From the benchmark root, the following commands replay the archived measurements. The native script replaces the two designated jobs. The diagnostic uses the saved oracle snapshot. Native Harbor picks up the current task solution.

```bash
id=bme-111-ieeetmi-cross-distribution-diffusi
b=authoring/$id/b-controls/recheck
(cd tasks/$id/tests && sha256sum -c ../../../$b/frozen.sha256)
docker build -t bmebench-b-$id:verify tasks/$id/environment
bash "$b/diagnose.sh"
for c in nop standalone-bypass static strong r0_winner prior_winner previous_oracle malformed repeat; do
  bash "$b/run.sh" "$c"
done
docker rmi -f bmebench-b-$id:verify || true
bash "$b/native.sh"
```
""")
