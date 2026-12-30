from pathlib import Path
import json,datetime
here=Path(__file__).resolve().parent
a=here.parent
task=a.name
jobs=a.parents[1]/'synth/b-verify-jobs'
def read(p):
    return json.loads(p.read_text())
def trial(k):
    p=next((jobs/(task+'-'+k)).glob('*/result.json'))
    data=read(p)
    assert data['exception_info'] is None
    v=data['verifier']
    dt=lambda key:datetime.datetime.fromisoformat(v[key].replace('Z','+00:00'))
    t=(dt('finished_at')-dt('started_at')).total_seconds()
    return read(p.parent/'verifier/results.json'),t,p.parent.name
oracle,t,oid=trial('oracle')
nop,nt,nid=trial('nop')
runs={x.parent.name:read(x) for x in here.glob('*/results.json')}
def values(d):
    return [c['value'] for c in d['cases'][-8:]]
def table(data):
    print('| Axis | Ceiling | Oracle | Margin | '+' | '.join(list(data)[1:])+' |')
    print('|---|---:|---:|---:|'+'---:|'*(len(data)-1))
    for i,case in enumerate(oracle['cases'][-8:]):
        b=case['limit']
        v=values(data['Oracle'])[i]
        print(f"| {case['name']} | {b} | {v:.12f} | {100*(1-v/b):.3f}% | "+' | '.join(f'{values(d)[i]:.12f}' for d in list(data.values())[1:])+' |')
def matrix(keys):
    print('| Control | Pass | Fail | Reward | Failed aggregate bounds |')
    print('|---|---:|---:|---:|---|')
    for key in keys:
        d=runs[key]
        r=(here/key/'reward.txt').read_text().strip()
        misses=', '.join(c['name'] for c in d['cases'][-8:] if not c['pass']) or 'none'
        if key in ('nop','standalone-bypass'): misses='unavailable'
        print(f"| {key} | {d['counts']['pass']} | {d['counts']['fail']} | {r} | {misses} |")
print(f"""# Independent verification of paired alignment export

**needs_a_repair**. Two classical policies earned 1.0 on all 21 mandatory checks. The strong baseline stopped at 93% joint mass or 18 hypotheses. A separate greedy selector imposed nine pairs and eight rows per input. Neither needed cross-pair feedback. The public ranges leave indel prevalence and ambiguity unspecified. The result depends on the workload distribution.

## Public review and independence

All 17 handoff hashes matched. I found no prohibited provenance or host metadata. The institutional MIT notice remains intact. The authorized ARM64 base inherits root. The public task explicitly uses the CPU and zero GPUs. The driver exercises upstream batched BWT seeding, suffix recovery, strand handling and insert priors. The scoring rules specify ties, normalization and equality of rows. I preserved the prior verifier and controls in previous-B.HpIso1 without reading them, froze the independent tests in b-controls/frozen.sha256, then inspected the solution and replay material.

## Native Harbor 0.28.0

| Agent | Trial | Reward | Pass / total | Exceptions | Verifier seconds |
|---|---|---:|---:|---:|---:|
| oracle | {oid} | 1.0 | {oracle['counts']['pass']}/21 | 0 | {t:.6f} |
| nop | {nid} | 0.0 | {nop['counts']['pass']}/21 | 0 | {nt:.6f} |

The 600 s timeout is {600/t:.2f} times oracle verification. Each continuous margin uses 100 × (1 − value / ceiling). The minimum exceeds 15%. Wide margins and low average work indicate insufficient pressure on this suite. Full precision is in the trial and control results.json files.

## Frozen suite
""")
table({'Oracle':oracle,'Strong':runs['strong-competent-baseline'],'Greedy':runs['greedy'],'Archived adaptive':runs['adaptive']})
print()
matrix(['nop','standalone-bypass','naive','strong-competent-baseline','greedy','adaptive','budgeted','conservative'])
print("""
The 21 checks comprise one build, 12 valid complete streams and eight numeric bounds. Invalid prerequisites fail dependent checks. The bypass compiled and ran separately but changed driver.cpp. The starter returned zero picks. The naive control uses a central gap and the first eligible locus. The classical controls use the previous independent B search with full state partitions, up to 24 best-first paths per state above a relative cutoff, deduplication and joint rescoring. Greedy adds half of the two newly covered marginals to joint gain. Adaptive replays the archived winning policy unchanged. Budgeted and conservative change its work target from 11.2 to 9.35 and 8.25. These variants share code and are sensitivity checks.

| Family | Oracle J | M | A | U | Strong J | M | A | U |
|---|---:|---:|---:|---:|---:|---:|---:|---:|""")
for x,y in zip(oracle['cases'][1:13],runs['strong-competent-baseline']['cases'][1:13]):
    print('| '+x['name']+' | '+' | '.join(f'{v:.9f}' for c in (x,y) for v in c['metrics'].values())+' |')
print("""
Each regime uses seed 804175 + 1537i, 20 panels of 48 pairs and 1/12 pooled weight. The maxima are independent by column. The panels vary conversion, strand, related fragments, repeat length, dropout, insert tails, quality and library mix. They exercise span 32–144, both signs of band-edge gaps, N calls, extreme opening probabilities and equal windows. Every pair had a hit in a separate upstream preflight. Malformed panels fall outside the contract.

The main-container verifier builds from checked sources and fixed prefixes, checks selected row strings before serialization and independently reconstructs hits. The scorer sums over successive matched positions separated by zero or one maximal gap run of up to 16 bases. It validates each step, endpoints, duplication, consumption and eligibility. It combines state-specific mate products before normalization and uses full partner partitions for marginals. A private exhaustive 46-path check agreed within 4e-16 relative error in both states and rejected seven malformed paths per state.

Each static candidate runs under an unprivileged UID inside a fresh verification directory with an empty filesystem apart from the executable, 1 GiB address space and 32 MiB output. The build has 150 s and execution with scoring shares 360 s. No custom syscall filter is installed. Fixed-source and output checks cannot prove arbitrary C++ obeys the no-I/O rule. Manual Docker runs used two CPUs, 3 GiB and no network. Peak measured manual memory was %d bytes.

## Additional replay on the previous calibration suite

This separate diagnostic uses the preserved previous verifier with the current ceilings. Its regime checks also apply worst bounds. Joint reduces the marginal bonus from 0.35 to 0.035 at a target of 8.25. It uses a single adaptive pair price and no row price.
"""%max(int(p.read_text().strip().splitlines()[-1]) for p in here.glob('*/log')))
table({'Oracle':runs['previous-oracle'],'Conservative':runs['previous-conservative'],'Joint':runs['previous-joint']})
print()
matrix(['previous-oracle','previous-conservative','previous-joint'])
print("""
## Repair and reproduction
 
On the archived suite, the joint control passes every check. Its largest cost relative to the oracle is pooled A at about 1.109 times the oracle. Keeping 15% oracle headroom requires each ceiling to be at least 1/0.85 or 1.17647 times the corresponding oracle cost. No choice of those eight ceilings alone can reject this control while retaining the required reserve on that suite. Change the workload, improve the oracle operating point or revise the public objective before recalibration.

The new generator gives only 6 of each 48 pairs deliberate gaps on both ends. The archived calibration concentrates gaps on short repeats much more often. Specify a reproducible range of burdens for paired ambiguous gaps and repeated windows in the public workload description. Validate both the concentrated and diffuse regimes against the simple controls before changing bounds. On the new suite the strong control spends less work than the oracle on average, so tightening work alone cannot separate them. Check held-out seeds, each worst column and the required 15% oracle reserve together.

From the benchmark root run the following commands. The Harbor script replaces the two named job directories.

```bash
id=bme-133-bioinformati-fast-genomic-read-ali
c=authoring/$id/b-controls
sha256sum -c "$c/frozen.sha256"
docker build -t bmebench-b-$id:verify tasks/$id/environment
for k in nop standalone-bypass naive strong-competent-baseline greedy adaptive budgeted conservative
do
  bash "$c/run.sh" "$k"
done
for k in oracle conservative joint
do
  bash "$c/replay.sh" "$k"
done
docker rmi -f bmebench-b-$id:verify || true
bash "$c/harbor.sh"
```
""")
