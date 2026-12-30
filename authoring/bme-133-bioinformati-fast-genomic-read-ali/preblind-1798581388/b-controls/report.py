from pathlib import Path
import json,datetime
b=Path(__file__).resolve().parent
a=b.parent
task=a.name
jobs=a.parents[1]/'synth/b-verify-jobs'
load=lambda p:json.loads(p.read_text())
data={}
print("""# Independent verification of paired alignment export

## Blind audit

All 17 public hashes matched. No prohibited attribution, host or mirror strings were found. The MIT notice names the institutional rights holder. The base image is bmebench-base-compbio-gpu on ARM64 with the default root user. The public contract requests CPU execution and zero GPUs. The fixed BWT, interval seeding, suffix lookup and insert scoring run for every panel. The indices and orientations they return determine the denominator. This is a synthetic targeted alignment workload with no clinical efficacy claims.

I preserved the previous tests unopened outside the task. I wrote and hashed a complete independent verifier before reading solution files. The first manual oracle trial had worst A of 12.67916667 and U of 10.74895833, below the required 15% margin. I calibrated only the generator after that blind freeze. I reduced the frequency of identical fragments, introduced missing calls and ambiguous insertions, and reduced the share of simultaneous gaps. The second run still had pooled A of 10.39661458. The final run uses both one-base and eight-base dropout offsets and restores one clean mate in a subset of double-gap pairs. Initial and intermediate generators and both hash manifests are in b-controls. The scoring implementation, public inputs, ceilings and oracle were unchanged. All reported controls and Harbor runs use the final freeze.

## Independent checks

Each of 12 deterministic streams contains 20 panels of 48 pairs. The seed is 3197107 + 7919 times the zero-based stream index. Equal pair counts give each family weight 1/12. Regimes cover short and long windows, conversion and reversed chemistry, quality bursts, sparse and dense gap openings, identical copies, insert tails, ambiguous calls, band-edge gaps and switching states. A single failed mandatory check zeros the reward.

The grader compares immutable units and both prefixes against frozen copies, builds in a fresh directory and runs a static mapper as an unprivileged user in a chroot with a 1 GiB address-space limit and 32 MiB file limit. Manual runs also use a 3 GiB cgroup, two CPUs and no network. The audit executable links only frozen sources. Its forward recurrence sums over the preceding match and each possible intervening gap of up to 16 bases. Independent path parsing enforces the band, endpoints, consumption, adjacency and uniqueness. Shared-state products give the denominator and all-partner marginals. The private check.cpp compared 128 small forward sums with 7,596 enumerated paths and rejected nine malformed paths. The fixed stream contract requires valid inputs, so malformed data tests target submissions.

## Native Harbor 0.28.0

| Agent | Reward | Verify seconds | Timeout multiple | Exceptions | Trial |
|---|---:|---:|---:|---:|---|""")
for name in ['oracle','nop']:
    path=jobs/(task+'-'+name)
    trial=next(path.glob('*/result.json'))
    r=load(trial)
    assert r['exception_info'] is None and load(path/'result.json')['stats']['n_errored_trials']==0
    v=r['verifier']
    sec=(datetime.datetime.fromisoformat(v['finished_at'])-datetime.datetime.fromisoformat(v['started_at'])).total_seconds()
    reward=float((trial.parent/'verifier/reward.txt').read_text())
    assert reward==r['verifier_result']['rewards']['reward']==float(name=='oracle')
    data[name]=load(trial.parent/'verifier/results.json')
    print(f'| {name} | {reward} | {sec:.6f} | {600/sec:.2f} | 0 | {trial.parent.name} |')
    if name=='oracle': oracle_time=sec
assert data['oracle']==load(b/'oracle3/results.json')
assert data['nop']==load(b/'nop/results.json')
for name in ['standalone-bypass','naive','strong-competent-baseline','lower-cutoff','tuned','refined']:
    data[name]=load(b/name/'results.json')
print("""
## Discrimination

| Submission | Passed | Failed | Regimes failing | Reward |
|---|---:|---:|---:|---:|""")
for name,d in data.items():
    c=d['counts']
    fails=sum(not x['pass'] for x in d['cases'][1:13]) if c['total']==21 else 'build gate'
    print(f"| {name} | {c['pass']} | {c['fail']} | {fails} | {float(c['fail']==0)} |")
print("""
The starter returns no picks. The standalone driver compiled and emitted a smoke placement but failed source integrity. The naive control uses one centered gap and the first hit. The competent control uses exact forward normalization and best-first traceback from a Viterbi table, retaining up to 24 paths per state above a relative 1e-4 floor. It rescores the union under both states and ranks the Cartesian products using the shared mixture. It keeps up to 64 pairs above a posterior cutoff with a best-pair fallback. The four versions differ only in that cutoff. The first spends too little on mate coverage.

| Check | Ceiling | Oracle | Oracle margin | Strong 0.008 | Strong 0.003 | Strong 0.0026 | Strong 0.0024 |
|---|---:|---:|---:|---:|---:|---:|---:|""")
for i in range(13,21):
    x,y,z,t,u=[data[n]['cases'][i] for n in ['oracle','strong-competent-baseline','lower-cutoff','tuned','refined']]
    m=100*(1-x['value']/x['limit'])
    assert m>=15
    print(f"| {x['name']} | {x['limit']} | {x['value']:.12g} | {m:.2f}% | {y['value']:.12g} | {z['value']:.12g} | {t['value']:.12g} | {u['value']:.12g} |")
print("""
Margin is the unused fraction of the ceiling. The 21 checks count one build, twelve regime checks and eight aggregate ceilings. Full precision values are in results.json for each run.

## Reproduction

From the benchmark root, build the task environment with the designated tag and run the following commands. Use fresh Harbor job names or archive the previous job directories first. The private launcher records logs and peak cgroup bytes in each control directory.
""")
print(f"""~~~bash
id={task}
b=authoring/$id/b-controls
docker build -t bmebench-b-$id:verify tasks/$id/environment
for mode in oracle3 nop standalone-bypass naive strong-competent-baseline lower-cutoff tuned refined
do
    bash "$b/run.sh" "$mode"
done
bash "$b/harbor.sh"
docker rmi -f bmebench-b-$id:verify || true
~~~""")
assert data['refined']['counts']['pass']==21
print("""
## Decision and reproducible counterexample

**needs_a_repair**. The refined control scores 1.0 using one global threshold of 0.0024 for every pair. It does no marginal calculation, row reuse optimization or regime-specific budgeting. It operates entirely through both required functions. This is a discrimination failure on the frozen workload. The cutoff sweep used grader feedback, so it does not estimate a blind agent success rate.

For a minimal replay run the build above and invoke b-controls/run.sh with argument refined. The installer substitutes 0.0024 for 0.008 in select.inc. The limiting regimes are long for mate loss (0.051709588445), short for paired work (12.810416667), and low_quality for row work (9.497916667). The full run used 175,996,928 peak cgroup bytes. The 0.0026 run missed only long by 0.000279982538 on mate loss.

Role A should recalibrate against this sweep and independent seeds. On this suite, trial ceilings of 11.1 pooled A, 12.1 worst A and 0.049 worst M would preserve oracle margins of 19.09%, 15.38% and 19.58% respectively. They would reject the passing control in short, long, low_quality, twins and unknown. These candidate bounds need fresh validation across Role A populations, especially worst A. If those populations leave too little margin, increase the share of panels that reward distinct mate coverage and row reuse, then remeasure both implementations. No public threshold was changed here.
""")
