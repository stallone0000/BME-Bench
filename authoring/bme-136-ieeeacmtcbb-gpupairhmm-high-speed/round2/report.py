import json,re
from pathlib import Path
base=Path(__file__).resolve().parent
roles='dev1 dev2 fresh1 fresh2 nop standalone_bypass decoupled_or_static strong_competent_baseline same_plan multistart independent_baseline'.split()
def load(r):
    return json.loads((base/r/'results.json').read_text())
def elapsed(r):
    return int(re.search(r'elapsed_ns=(\d+)',(base/(r+'.log')).read_text())[1])/1e9
def reward(r):
    return float((base/r/'reward.txt').read_text())
def violations(r):
    return [x['name'] for x in load(r)['cases'] if not x['pass'] and 'limit' in x]
def failures(r):
    return {s.split('/')[0] for s in violations(r)}-{'pooled'}
for i,r in enumerate(roles):
    assert reward(r)==int(i<4),r
    if i<4:
        assert elapsed(r)<=120 and load(r)['counts']['pass']==125
        assert load(r)['cases']==load(roles[i^1])['cases']
    if i>=6:
        assert sum(x['pass'] for x in load(r)['cases'] if 'tolerance_fraction' in x)==60
assert load(roles[7])['families']['pooled']==load(roles[8])['families']['pooled']
assert len(failures(roles[7]))==12
print("""# Role A discrimination repair

Role B's five-penalty frequency planner had passed 125/125. The former six quartets produced zero idle work under the reference. Both copies of the winning planner now fail on work and storage in every regime. All 60 numerical panels pass with either implementation of its kernels.

## Execution and workload

The fixed driver interns the submitted cuts, orders real jobs, converts the five-letter sequences on device, and dispatches four warps per block. The upstream layout, shared emission table, lane shuffles and reduction sit on the path to the binary results. The editable state propagates probability and weighted extension counts. The right sweep excludes initial vertical movement at the seam. The join combines internal endpoints, fresh starts and crossings. A separate CPU column sweep checks every valid state and total, and unsplit evaluation checks every complete pair. Fixed-source hashes and rebuilding exclude a separate executable. Native code checks do not establish security against arbitrary hostile submissions.

Twelve regimes each contain five panels. They cover minimal inputs, lane boundaries, ambiguous bases, high-confidence mismatches, indel bursts, asymmetric penalties, repeats, duplicates, long reads, GC bias, quality drift and maximum batch counts. Apart from one minimal panel, four families have 6, 7, 7 and 8 flank alleles. A cycle plus sampled recombinations gives variable reuse. Opposing changes in flank lengths, mutations, multiple cuts through conserved sequence and unequal integer length multiplicities couple sharing to skew and block occupancy. Actual reads include insertions and deletions. These synthetic panels measure computation, without clinical claims.

The reference builds directional tries and scores connected sets of feasible cuts, with bundle and individual improvements. It now tests simultaneous translation using mean distinct job lengths, then local translations, scoring actual sorted block waste with increased weight. No seed, planted sequence, regime ID or target split enters the oracle. Public changes clarify indexing and adjust the ceilings. The path measure and numerical tolerances remain unchanged. The contract specifies one-based path coordinates, zero-based arrays and warp time, excluded padding, seam ownership, start and endpoint rules, stable equal-length ordering and free plan ties. There is no external clock or inter-panel history.

## Offline ARM64 Docker runs

Each run uses a fresh GPU container with two CPUs and a 3 GiB cgroup. The 600 s verifier cap includes compilation and audit. Dev uses 285613 + 101k + j. The independent draw uses 64178291 + 101k + j with unchanged generator and limits. Repeated runs match every recorded case including floating-point errors. The public smoke passed separately.

|Run|Checks passed|Failed|Failed regimes|Reward|Seconds|Peak cgroup bytes|
|---|---:|---:|---:|---:|---:|---:|""")
for r in roles:
    c=load(r)['counts']
    peak=re.search('peak=(\\d+)',(base/(r+'.log')).read_text())[1]
    print(f"|{r}|{c['pass']}|{c['fail']}|{len(failures(r))}|{reward(r)}|{elapsed(r):.3f}|{peak}|")
gpu=[int(s.split()[2]) for s in (base/'device-miB.log').read_text().splitlines() if s.split()[2].isdigit()]
print(f"""
Slowest oracle leaves {600/max(map(elapsed,roles[:4])):.2f}× timeout coverage. The largest sampled engine device footprint was {max(gpu)} MiB via nvidia-smi. Sampling is not a continuous peak counter. The fixed driver allocates at most 2,560 boundary records of 6,160 bytes each plus under 1 MiB of reads, fragments, indices, answers and edges. GB10 uses unified memory.

The standalone CPU program ran its own likelihood calculation on smoke. The verifier rebuilt the untouched starter, so it received the same checks as nop. Static uses correct device code and midpoint cuts. The strong control uses byte-identical competent.inc, state.inc, join.inc and install.py from b-controls/recheck. The same_plan control swaps in oracle kernels. Multistart tries grid, random and frequency seeds with star and pair moves. Independent_baseline is the earlier three-penalty planner.

|Control|L|R|B|S|W|Regime failures by axis L/R/B/S/W|
|---|---:|---:|---:|---:|---:|---|""")
for r in roles[4:]:
    v=load(r)['families']['pooled']
    ns=[sum(s.endswith('/'+k) and not s.startswith('pooled') for s in violations(r)) for k in 'LRBSW']
    print('|'+r+'|'+'|'.join(f'{v[k]:.9f}' for k in 'LRBSW')+'|'+'/'.join(map(str,ns))+'|')
print("""
## Headroom

Unused percent is 100 × (1 − value / ceiling). Each entry gives the measured ratio and unused percent. Pooled ceilings are 0.108, 0.108, 0.216, 0.0390 and 0.00680. Regime ceilings are 0.109, 0.109, 0.218, 0.0398 and 0.00695.

|Suite|Scope|L|R|B|S|W|
|---|---|---:|---:|---:|---:|---:|""")
for r in roles[:4:2]:
    rows={}
    for c in load(r)['cases']:
        if 'limit' not in c:continue
        a,k=c['name'].split('/')
        margin=100*(1-c['value']/c['limit'])
        assert 15<=margin<=24,(r,a,k,margin)
        rows.setdefault(a,[]).append(f"{c['value']:.7f} ({margin:.2f}%)")
    for a,v in rows.items():print('|'+r+'|'+a+'|'+'|'.join(v)+'|')
print("""
Numerical tolerances are correctness gates. Maximum consumed fractions follow. All plans were legal, all records complete and all numerical checks passed in both oracle suites.

|Suite|Left|Right|log10p|Mean|
|---|---:|---:|---:|---:|""")
for r in roles[:4:2]:
    print('|'+r+'|'+'|'.join(f"{max(c['tolerance_fraction'][k] for c in load(r)['cases'] if 'tolerance_fraction' in c):.9g}" for k in ['left','right','log10p','mean'])+'|')
print("""
## Reproduction

From the benchmark root run

```bash
id=bme-136-ieeeacmtcbb-gpupairhmm-high-speed
docker build -t bmebench-a-$id:dev tasks/$id/environment
bash authoring/$id/check.sh """+' '.join(roles)+"""
docker rmi -f bmebench-a-$id:dev
```

The private round2 directory contains per-run JSON, timing logs, device samples and solution/test digests. PUBLIC-HANDOFF.md covers the 14 public files. PROVENANCE.md maps the pinned implementation to paper sections.
""")
