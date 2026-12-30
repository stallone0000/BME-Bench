from pathlib import Path
import json,datetime
b=Path(__file__).resolve().parent
jobs=b.parents[2]/'synth/b-verify-jobs'
runs={}
print("""# Independent paired alignment review

**needs_a_repair**. The submitted oracle passes the public thresholds but pooled J leaves only 2.049% headroom. The 15% review margin requires J ≤ 0.14535. This is the only release blocker. No public files, thresholds or solution files were changed.

## Public audit and independent implementation

All 17 public SHA-256 hashes matched. No prohibited citation, identifier, host, path or mirror appeared. The institutional MIT notice remains. The authorized ARM64 image inherits root. The driver uses actual batched BWT seeding, sampled suffix recovery, two orientations and upstream insert scoring. This task explicitly specifies CPU execution and zero GPUs. The public contract defines ties, work accounting, state sharing and normalization. I moved prior grading material into prior-B.RSbsDt, built from public files and recorded b-controls/freeze.sha256 before opening solution or prior controls. The final hashes match.

The executable test.sh rebuilds from fresh source, checks all fixed units and both prefixes, links the frozen driver with an index and path guard, and runs each regime in a fresh unprivileged process with only the static mapper in its root. Address space is capped at 1 GiB and output at 32 MiB. Manual controls also ran with 3 GiB total memory, two CPUs and networking disabled. The native oracle cgroup peak observed during verification was 234606592 bytes. Source checks and isolation deter ordinary bypasses. They do not prove arbitrary submitted C++ is free of side effects.

The separate scorer reconstructs eligibility using the original index. A forward recurrence sums all paths ending in M, with either adjacency or one complete gap of up to 16 bases between matches. Direct path evaluation checks endpoints, band, consumption, alphabet, adjacency and unique triples. Products use the same state across both ends. TV is summed as positive excess on the exported support, equivalent to half the full L1 distance. Private unit.cpp exhaustively enumerated a short two-state example within 1e-12 relative error and tested malformed paths. No undocumented malformed input or subgroup threshold is imposed.

## Native Harbor 0.28.0

| Agent | Trial | Reward | Passed | Failed | Exceptions | Verifier s |
|---|---|---:|---:|---:|---:|---:|""")
def read(p):return json.loads(p.read_text())
for name in ('oracle','nop'):
    job=jobs/(b.parent.name+'-'+name)
    trial=next(job.glob('*/result.json')).parent
    data=read(trial/'result.json')
    assert data['exception_info'] is None and read(job/'result.json')['stats']['n_errored_trials']==0
    v=data['verifier']
    seconds=(datetime.datetime.fromisoformat(v['finished_at'])-datetime.datetime.fromisoformat(v['started_at'])).total_seconds()
    runs[name]=read(trial/'verifier/results.json')
    reward=(trial/'verifier/reward.txt').read_text().strip()
    c=runs[name]['counts']
    print(f"| {name} | {trial.name} | {reward} | {c['pass']} | {c['fail']} | 0 | {seconds:.6f} |")
    if name=='oracle':ratio=600/seconds
print(f"""
The 600 s timeout provides {ratio:.2f}× the oracle verification time. There are 25 checks on complete output. Invalid regimes prevent aggregation, and invalid sources prevent execution.

## Wrong controls

| Control | Reward | Passed | Failed | Failed checks |
|---|---:|---:|---:|---|""")
for name in ('nop','standalone-bypass','naive','strong-competent-baseline','archived-mass','greedy','adaptive'):
    if name!='nop':runs[name]=read(b/name/'results.json')
    c=runs[name]['counts']
    fail=', '.join(k for k,v in runs[name]['families'].items() if not v)
    print(f"| {name} | 0.0 | {c['pass']} | {c['fail']} | {fail} |")
print("""
The standalone executable replaces the driver. The naive policy picks a central gap at the first hit. The new strong policy uses the archived independent two-state forward and best-first path search, rescoring up to 24 paths per state and pruning to 128 high-mass pairs. It greedily evaluates all six normalized costs after each possible addition and returns the best prefix through 64. Its myopic choices lose joint support and distort both projections. Archived winners include the 93% mass or 18-pick rule, fixed nine-pair/eight-row greedy rule and original adaptive price policy. All failed.

## Measured costs and repair experiment

Headroom is 100 × (1 − cost / ceiling). The last two columns use a private Docker replay changing the oracle pair coefficient from 0.019 to 0.015. All other terms and the verifier stay fixed.

| Axis | Ceiling | Native oracle | Margin | Strong | Replay | Replay margin |
|---|---:|---:|---:|---:|---:|---:|""")
runs['moderate']=read(b/'moderate/results.json')
def vals(name):return {c['name']:c['value'] for c in runs[name]['cases'] if 'value' in c}
for c in runs['oracle']['cases']:
    if 'limit' not in c:continue
    k=c['name'];l=c['limit'];v=c['value'];s=vals('strong-competent-baseline')[k];m=vals('moderate')[k]
    print(f'| {k} | {l} | {v} | {100*(1-v/l):.3f}% | {s} | {m} | {100*(1-m/l):.3f}% |')
print("""
## Workload and counterexample

Each row covers 40 shuffled panels of 24 pairs with seed 908172 + 119 × zero-based regime number. Every regime has 600 pairs with both lengths changed and 504 with both lengths off by one. The generator uses 12–18 repeat-gap panels with a run-boundary homolog. A separate scan found 9–24 panels with duplicate oriented windows. Cases include low-quality mismatches, whole missing ends, highly asymmetric conversion, 5-sigma inserts, 144-base windows and ±8 indels. The pooled J counterexample is the mean of the following equally weighted regime values.

| Regime | Oracle J | Strong J | Replay J |
|---|---:|---:|---:|""")
for i in range(1,13):
    print('|',runs['oracle']['cases'][i]['name'],'|',*[str(runs[n]['cases'][i]['metrics']['J'])+' |' for n in ('oracle','strong-competent-baseline','moderate')])
print("""
## Reproduction

Run from the repository root. The native script replaces the two named job directories. The manual scripts use ephemeral containers and write evidence under b-controls.

```bash
id=bme-133-bioinformati-fast-genomic-read-ali
b=authoring/$id/b-controls
python3 -B "$b/check.py"
bash "$b/native.sh"
docker build -t bmebench-b-$id:verify tasks/$id/environment
for c in standalone-bypass naive strong-competent-baseline archived-mass greedy adaptive; do
  bash "$b/run.sh" "$c"
done
bash "$b/moderate.sh"
bash "$b/price.sh"
docker rmi -f bmebench-b-$id:verify || true
```

The more aggressive 0.011 coefficient in price.sh reduced pooled J to 0.09868915251213534 but raised worst A to 20.1 against 21.5. Prefer the moderate change and revalidate on Role A's separate suites before promotion.
""")
