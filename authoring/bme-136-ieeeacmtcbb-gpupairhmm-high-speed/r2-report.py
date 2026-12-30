from pathlib import Path
import re,json,hashlib,statistics
from fractions import Fraction
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
d=a/'r2-verify'
oracles=['dev2','dev3','fresh1','fresh2','fresh3']
controls=['r1_winner','r1_with_resume','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop']
names=oracles+controls
verified={}
axis='LRMSWC'
headroom=[]
contract=(t/'environment/CONTRACT.md').read_text()
limits=[list(map(Fraction,p)) for p in re.findall(r'\| `(0\.\d+)` \| `(0\.\d+)` \|',contract)]
assert len(limits)==6
def head(x):
 return 100*(1-Fraction(x['num'],x['den'])/Fraction(str(x['ceiling'])))
def vals(m):
 return ' / '.join(format(x['num']/x['den'],'.6f') for x in m.values())
def span(v):
 return f'{min(v):.2f}–{max(v):.2f}%'
for name in names:
 p=d/name
 j=json.loads((p/'results.json').read_text())
 log=(d/(name+'.log')).read_text()
 seed=int(re.search(r'BASE_SEED = (\d+)',log)[1])
 assert seed==dict(fresh1=583761944,fresh2=583761944,fresh3=420096137).get(name,705832)
 for f in (t/'tests').iterdir():
  raw=f.read_bytes()
  if f.name=='gen_workloads.py':raw=raw.replace(b'BASE_SEED = 705832',('BASE_SEED = '+str(seed)).encode())
  assert hashlib.sha256(raw).hexdigest()+'  /tests/'+f.name in log
 elapsed=int(re.search(r'elapsed_ns=(\d+)',log)[1])/1e9
 peak=int(re.search(r'peak=(\d+)',log)[1])/2**20
 assert float((p/'reward.txt').read_text())==j['reward']==float(name in oracles)
 cases=j['cases']
 assert all(c['pass'] for c in cases if c['family'].startswith(('F01','F04')))
 assert len(cases)>=6
 build=cases[1]['detail']['elapsed_sec']
 engine=cases[4]['detail']['elapsed_sec']
 mem=cases[4]['detail']['combined_mem_kib']
 ms=[c['detail']['metrics'] for c in cases if 'metrics' in c['detail']]
 fail=sum(not all(x['pass'] for x in m.values()) for m in ms[:-1])
 if name in ['nop','standalone_bypass']:
  assert not ms and not cases[2]['pass'] and not cases[5]['pass']
 else:
  assert len(ms)==13 and all(c['pass'] for c in cases[:6])
  for k,ceil in zip(axis,limits):
   for i,m in enumerate(ms):
    x=m[k]
    assert Fraction(str(x['ceiling']))==ceil[int(i<12)]
    assert (head(x)>=0)==x['pass']
   for part in ['num','den']: assert sum(m[k][part] for m in ms[:-1])==ms[-1][k][part]
 if name in oracles:
  assert len(cases)==19 and build<=60 and engine<=30 and elapsed<=150
  for m in ms:
   for x in m.values():
    v=head(x)
    assert 15<=v<=24,(name,x)
    headroom.append(float(v))
 elif ms:
  assert fail>=4 and not cases[-1]['pass']
 verified[name]=dict(seed=seed,elapsed=elapsed,build=build,engine=engine,mem=mem,peak=peak,
                    passed=j['counts']['pass'],n=len(cases),reward=j['reward'],fail=fail,
                    metrics=ms,detail=cases[5]['detail'],edge=cases[2]['detail'])
for x,y in [('dev2','dev3'),('fresh1','fresh2')]:
 for k in ['metrics','detail']: assert verified[x][k]==verified[y][k]
assert 'All 78 archived' in (d/'identity.log').read_text()
rep=(d/'repeat.log').read_text()
assert 'All three pairs matched' in rep
for seed in (705832,583761944,420096137):
 hashes=re.findall(rf'{seed} [12] ([a-f0-9]{{64}})',rep)
 assert len(hashes)==2 and hashes[0]==hashes[1]
bounds=(d/'bound.log').read_text().splitlines()
lb=[]
for line in bounds:
 if line.startswith('seed'):continue
 n,den,_=line.split()[-3:]
 val=Fraction(int(n),1000000*int(den))
 assert val>Fraction(189,1000)
 lb.append(float(val))
assert len(lb)==39
def summary(name):
 v=verified[name]
 out=f"| `{name}` | {v['seed']} | {v['passed']}/{v['n']} | **{v['reward']}** | {v['build']:.2f} | {v['engine']:.2f} | {v['elapsed']:.2f} | {v['mem']/1024:.1f} | {v['peak']:.1f} |"
 return out
def table(name):
 v=verified[name]
 return f"| `{name}` | {v['fail']}/12 | {v['detail']['resumed']:,} | {vals(v['metrics'][-1])} |"
def margin(k):
 vs=[verified[name]['metrics'] for name in oracles]
 return f"| {k} | {vs[0][-1][k]['ceiling']:.4f} | {vs[0][0][k]['ceiling']:.4f} | {span([float(head(v[-1][k])) for v in vs])} | {span([float(head(m[k])) for v in vs for m in v[:-1]])} |"
def stats(name):
 v=verified[name]['detail']
 return f"| {verified[name]['seed']} | {v['checked_boundaries']:,} | {v['checked_answers']:,} | {v['resumed']:,} | {v['saved_cells']:,} | {v['min_exp_seen']} |"
runtime={k:limit/max(verified[n][k] for n in oracles) for k,limit in [('elapsed',600),('engine',120),('build',240)]}
status=dict(status='ready_for_b',round=2,task_id=a.name,subdomain='T05_CSB',stack='compbio-gpu',gpu_required=True,
            architecture='linux/arm64',gpu='NVIDIA GB10',commit_sha='3965d2d3313682532ebb53cceec4876cb4da7b24',
            real_system_mechanisms=['persistent GPU boundaries for directional restarts','multi-tile extended-exponent PairHMM moment transfer','causal cut-dependent admissions and evictions','six pooled and per-regime integer ratios'],
            r1_winner_killed=True,r1_winner_failed_regimes=verified['r1_winner']['fail'],
            wrong_controls_failed=len(controls),strong_baseline_failed_regimes=verified['strong_competent_baseline']['fail'],
            oracle_runs=len(oracles),oracle_passes=len(oracles),oracle_seeds=sorted(set(verified[n]['seed'] for n in oracles)),
            metric_headroom_pct=[round(min(headroom),4),round(max(headroom),4)],
            runtime_headroom_x={k:round(v,3) for k,v in runtime.items()},
            results={name:verified[name]['reward'] for name in names},evidence='r2-verify/')
report=f"""# Role A · Round 2 · {a.name}

**Ready for independent verification.** The oracle earned 1.0 in all five graded runs. All six controls earned 0.0. The prior winner and the two-observation baseline cleared the independent reference, then failed {verified['r1_winner']['fail']} and {verified['strong_competent_baseline']['fail']} regimes respectively. Across every pooled and individual service ceiling, measured oracle headroom was {span(headroom)}. The slowest full oracle run had {runtime['elapsed']:.2f}× time margin.

## What changed

The fixed pileup and evolving candidate haplotypes remain one variant-calling task. The source record in `PROVENANCE.md` maps the pinned Apache-2.0 implementation to the retained four-warp scheduling, coalesced PSSM, multi-tile shuffles, sequence conversion and reduction. The new code makes a persistent boundary a valid initial condition for a later and longer directional PairHMM sweep. The workloads and service targets are synthetic systems tests.

* **Irreversible decisions.** Only an actual prior join fragment may enter the cache. A planner can spend additional work on a current cut to make that boundary available to multiple future candidates. Shorter ancestors cannot be recovered later from their descendants. When a subclade disappears, retaining its state competes with the active panel. Streams run ten epochs, with staggered or abrupt replacement, occasional re-entry, shared inner sequence, recurrent alleles, sparse private branches and recombinant candidates. The read, quality, gap and repeat regimes include tile boundaries, ambiguous letters and underflow.
* **Execution.** Full-key exact hits remain free. In resume mode the driver finds the longest eligible same-side ancestor, removes those bases from the sequence before upload and sorts the physical jobs by remaining length. The warp sees a read-specific device pointer. Its initialization must preserve all rows and accepted totals, including the first left diagonal from the preceding lane or tile. The backward boundary excludes initial insertions and stops at the cut. All joins and cache compaction stay on the GPU.
* **Resource tradeoffs.** Six integer ratios constrain left and right residual cell counts, full boundary records, full-candidate skew, fill/drain plus within-block waiting, and admissions. Every regime and the pool are tested separately. Extra checkpoint cuts compete with sharing and skew. Smaller residuals can increase block imbalance. The driver executes each epoch before reading its successor. The old winner chooses the legal default mode.
* **Oracle.** Directional tries accumulate per-node support, cached depths and distinct live descendant demand. The planner ranks connected sets of shared cuts, updates marginal costs and selects nonoverlapping restart ancestors. Moving a current seam can materialize a selected ancestor. The planner prices both sides of the changed join and retains useful inactive entries if capacity remains. It sees neither future panels nor generator state.

## Mechanical exclusion of exact-hit-only plans

The job had no final workspace snapshot. `recover-r1.py` replayed the recorded source edits against the archived starter. The recovered files and byte-preserving injector are in `a-controls/r1_winner/`. `r1-identity.py` reproduced all 78 archived numerators and denominators exactly. The current fixed driver accepted all three unchanged editable regions. The original control passed the build, numerical and causal checks.

There is also a bound independent of the winning policy. Within each stream let f(k) count all candidate occurrences over all epochs for which full directional key k is an admissible fragment. Charge an occurrence using k the amount floor(10⁶ |k| / f(k)) / 10⁶. All occurrences using k together pay at most |k|. Without partial restarts the first use must execute at least that length, even with unlimited cache and hindsight. For each occurrence, independently minimize the two charges summed over a single legal cut. Weight these minima by the stream's total read length and divide their sum by N. This lower-bounds L + R for every exact-hit-only plan.

`r2-bound.sh` computes the bound using integer arithmetic. The three pooled lower bounds are {', '.join(f'{lb[i]:.7f}' for i in [12,25,38])} against a combined 0.1860 ceiling. Every individual regime exceeds its combined 0.1890 ceiling as well, with a minimum bound of {min(lb):.7f}. See `r2-verify/bound.log`. Thus exact caching alone cannot satisfy the work budgets even if the admissions ceiling is dropped.

## Container evidence

Offline arm64 Docker on NVIDIA GB10 SM 12.1, two CPUs, 3 GiB memory with swap disabled, one GPU available on this host. All containers used `--rm` and the requested `bmebench-a-{a.name}:r2` tag. The two image builds differ only in public documentation and Compose comments. The source and verifier digests are recorded in the run logs. Fresh runs replace only the generator seed in a private copy. During calibration an earlier shorter-flank panel allowed the two-observation policy to pass a host-side cost simulation. Increasing the conserved sequence relative to the variable arms made the cost of delayed admission measurable. Final ceilings and generator were frozen before the two held-out seeds.

| Run | Seed | Cases | Reward | Build s | Engine s | Verifier s | Sampled MiB | Cgroup peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(map(summary,names))}

Timing margins are limit divided by slowest oracle time. Build {runtime['build']:.2f}×, pooled invocation {runtime['engine']:.2f}× and total verification {runtime['elapsed']:.2f}×. The standalone replacement is built and smoke-tested before the verification timer starts. The auxiliary edge suite includes 1–256 base reads, 2–512 base haplotypes, 1–96 slots, resumed and exact boundaries and a minimum observed exponent of {verified['dev2']['edge']['min_exp_seen']}. The independent C++ checker recomputes full boundaries and unsplit answers. The causality probes compare the mode, cuts and retained keys in order under future mutation and stream permutation.

| Seed | Checked boundaries | Checked answers | Resumed read-jobs | Saved DP cells | Min exponent |
|---:|---:|---:|---:|---:|---:|
{chr(10).join(map(stats,['dev2','fresh1','fresh3']))}

The seed repeats agreed on every metric fraction and numerical summary. Additionally `r2-repeat.sh` compared full binary output hashes for two independent engine executions on each of the three seeds. See `r2-verify/repeat.log`. Both starter and installed oracle passed `make smoke`.

## Service margins and controls

Headroom is 100 × (1 − measured fraction / ceiling). These ranges use the unrounded integer ratios over all five runs, including every individual regime. `r2-report.py` asserts every fraction falls within 15–24% headroom and checks that the individual raw sums exactly reproduce the pooled data.

| Axis | Pool cap | Regime cap | Pool headroom | Regime headroom |
|---|---:|---:|---:|---:|
{chr(10).join(map(margin,axis))}

| Implementation | Failed regimes | Resumed read-jobs | Pooled L / R / M / S / W / C |
|---|---:|---:|---|
{chr(10).join(map(table,['dev2','fresh1','fresh3']+controls[:4]))}

* `r1_with_resume` gives the original cut and admission policy the full working restart-aware CUDA code, with restarts enabled.
* `strong_competent_baseline` uses the oracle's component search, residual costs, strategic recutting, GPU kernels and cache ranking. It requires two observations of a branch before spending admission bandwidth. This protects against short-lived branches but loses the second epoch of savings on new lineages.
* `decoupled_or_static` optimizes current cuts first, then ranks produced keys by length, multiplicity and decayed value. It can resume jobs, without moving cuts to create ancestors.
* `standalone_bypass` builds a working full oracle outside the workspace and installs only its executable. It passes the public smoke interface. The clean source rebuild ignores that executable. This and the untouched `nop` fail numerical checks before the SLA stage.

## Handoff

`PUBLIC-HANDOFF.md` contains 14 public digests. The public workspace has only the fixed source, minimal interface check, license, contract and build files. No hidden workloads or control code are copied into it. The full package was checked for identifying metadata, external locations and symlinks. Private logs are in `r2-verify/<run>/results.json`, `reward.txt` and sibling run logs. Reproduce with `bash r2-verify/replay.sh` from this directory. The Role B report in this directory describes the previous round. Round 2 validation here is Role A's Docker evidence, with independent review still pending.
"""
(a/'A-REPORT.md').write_text(report)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
print(json.dumps(status,indent=2))
