import json,datetime,sys
from pathlib import Path
b=Path(__file__).resolve().parent
a=b.parent.parent
task=a.name
jobs=Path('synth/b-verify-jobs')
def read(path):
    return json.loads(path.read_text())
def native(name):
    j=jobs/(task+'-'+name)
    d=next(j.glob('*/verifier'))
    trial=read(d.parent/'result.json')
    times=trial['verifier']
    seconds=(datetime.datetime.fromisoformat(times['finished_at'])-datetime.datetime.fromisoformat(times['started_at'])).total_seconds()
    reward=float((d/'reward.txt').read_text())
    err=read(j/'result.json')['stats']['n_errored_trials']
    return read(d/'results.json'),reward,seconds,err,d
oracle,orw,ot,oe,od=native('oracle')
nop,nrw,nt,ne,nd=native('nop')
replay=sorted(json.loads(line) for line in (b/'diagnostic.jsonl').read_text().splitlines())
assert [r[0] for r in replay]==list(range(12))
strong=read(b/'weighted.json')
plain=read(b/'strong.json')
keys=list(strong['pooled'])
diagnostic={'cases':[{'metrics':dict(zip(keys,r[1]))} for r in replay],
            'pooled':{k:sum(r[1][i] for r in replay)/12 for i,k in enumerate(keys)}}
delta=max(abs(oracle['cases'][i]['metrics'][k]-diagnostic['cases'][i]['metrics'][k]) for i in range(8) for k in keys)
def summarize(data):
    return [(m,data['pooled'][m],max(c['metrics'][m] for c in data['cases'])) for m in strong['pooled']]
def fmt(x):
    return str(x)
limits=[(.0352,.0376),(.00461,.00502),(.00213,.00250),(.00268,.00308),(.0182,.0247),(.537,.553)]
out=[]
def line(s=''):
    out.append(s)
line(f"""# Role B independent verification · Round 1

**Return to Role A.** The projected gradient baseline earns 1.0 on all twelve courses with a single-fraction planner. It uses only public information. This violates the discrimination requirement. Keep the frozen measurements for comparison.

## Blind design and audit

The nine public hashes match the handoff. The public files contain no identifying source or host details. The Apache license contains its standard license URLs. The image inherits root from the authorized ARM64 physics and robotics base. The task describes offline work and contains no explicit allow_internet setting in task.toml. Manual controls ran without networking. The contract specifies the formulas and inclusive boundaries. No clinical use is intended.

The earlier tests were set aside unread. The independent suite was hashed in `b-controls/r1/frozen.sha256` before opening the solution. Subsequent upstream inspection confirmed the randomized SVD split and lifted CVXPY objective and constraints. The trusted verifier uses both framework prefixes from the public files. It checks submitted prefixes and package initializer, runs split, constructs the lifted problem and assigns registered fluence and latent variables. The helper remains optional for candidates.

The six families use two variants each. Seed 78211 + 197 times family index + variant fixes all draws. Primary coefficients use field projections with truncated Gaussian spread. Dense scatter combines positive factors with unresolved texture. The variants mirror anatomy, reverse a smooth response gradient and vary volumes and organ parameters. Each fraction changes field output and redistributes intensity within its own field. Commissioned sweep windows rotate the most restricted field.

| Family | Grid | Fractions | Rank | Stress |
|---|---|---:|---:|---|
| short | 4×5×6 | 2 | 4 | limited recovery and 3.8 Gy fractions |
| drift | 5×6×6 | 6 | 6 | progressive output decline |
| reversal | 6×5×7 | 5 | 7 | alternating lateral offsets |
| asymmetric | 4×7×8 | 4 | 5 | sustained superior offset |
| output | 7×6×6 | 7 | 8 | rotating 0.71 and 1.17 gains |
| long | 8×5×8 | 8 | 10 | 320 beamlets and long accumulated history |

Each family contributes two of twelve equally weighted courses. Only Python source is snapshotted. Separate unprivileged workers receive private input copies and return fixed-size float64 data. Planning receives current telemetry and prior ledgers only. Each command is committed before advancing the transfer generator. The scorer checks cap, sweep, both dose paths, fraction peaks, organ means and split-volume biological hot tails, target counts and every individual field contribution. It rejects malformed or nonfinite outputs. Visible RSS is sampled at 100 ms with a 3 GiB ceiling. TERM at 548 s precedes KILL by 2 s. Workers have 15 s to exit. The verifier does not claim to sandbox arbitrary malicious code or detect every covert channel.

## Native Harbor 0.28.0

| Agent | Reward | Verify seconds | Exceptions | Peak sampled bytes |
|---|---:|---:|---:|---:|
| oracle | {orw} | {ot:.6f} | {oe} | {oracle.get('peak_bytes')} |
| nop | {nrw} | {nt:.6f} | {ne} | {nop.get('peak_bytes')} |

The 600 s outer timeout provides {600/ot:.3f}× oracle verification time. The required minimum is 4×. The initial CLI attempt failed its Docker availability check before starting a trial. The table uses the completed retry. Native receipts are in `{od}` and `{nd}`.

The native oracle passes eight individual courses before failing the exact cap in output variant 0. The runtime ratio only covers this partial evaluation. Full-suite timing remains unverified. Native nop returns an all-zero vector and fails the first course. Both rewards are 0.0.

For diagnosis only, `diagnose.sh` runs the unchanged oracle and logs cap violations while continuing with the original commands. It uses the frozen scoring formulas and cloned arguments in a single process. The maximum absolute discrepancy across the first 48 native measurements is {delta}. All oracle measurements below are diagnostic, with no valid native pooled score. The complete replay is in `diagnostic.jsonl`.

## Discrimination

| Candidate | Pass | Fail | Reward | Observation |
|---|---:|---:|---:|---|""")
for role,detail in [('nop','Zero fluence'),('standalone-bypass','Compiles and replaces framework'),('static','Fixed 0.9 nominal command'),('archived','Archived Round 0 weighted completion and nominal optimization'),('strong','Matrix completion with feedback QP'),('weighted','Same QP with projected sparse refit'),('crash','Planner exception'),('shape','Two-dimensional command'),('nan','Nonfinite command')]:
    data=read(b/(role+'.json'))
    c=data['counts']
    reward=(b/(role+'.log')).read_text().splitlines()[-1]
    line(f"| {role} | {c['pass']} | {c['fail']} | {reward} | {detail} |")
line("""
An early rejection counts all unfinished cases as failures. A pooled failure invalidates every case. The plain completion controller fails individual Delivery in these families — """+', '.join(sorted({c['family'] for c in plain['cases'] if 'Delivery' in c['errors']}))+""". The stronger control performs 40 low-rank completion iterations and 55 nonnegative projected gradient steps on the original support. Its residual gradient is 0.01 E + E P Pᵀ + G Gᵀ E with step 0.54. Each fraction it solves a convex quadratic program using the current transfer, remaining target deficit, organ and smoothness penalties, exact sweep constraints and conservative residual dose bounds. It does no future transfer forecasting or multi-fraction optimization.

Round 0 fails pooled Delivery at 0.0033569887572632746 against 0.00268 and Target at 0.02249125332671365 against 0.0182.

## Ceiling comparison

Headroom is 100 times (ceiling − oracle) / ceiling. The table uses unrounded measurements for comparisons.

| Axis | Aggregation | Oracle | Strong refit | Plain completion | Ceiling | Headroom |
|---|---|---:|---:|---:|---:|---:|""")
defects=['Projected gradient CSR refit with a myopic feedback QP scored 1.0 (12/12). Pooled Delivery 0.00210496423900566 <= 0.00268 and Target 0.013792415023576548 <= 0.0182.']
if ot>150: defects.append(f'Native oracle verification took {ot:.6f} s, exceeding the 150 s maximum for 4x timeout margin.')
if orw!=1: defects.append(f'Native oracle reward {orw}. Output variant 0 exceeds the strict cap (3.795 > 3.7949999999999995). Clip in machine units after rescaling.')
for i,(x,y,z) in enumerate(zip(summarize(diagnostic),summarize(strong),summarize(plain))):
    for k,tag in enumerate(['mean','maximum'],1):
        limit=limits[i][k-1]
        head=100*(1-x[k]/limit)
        line(f'| {x[0]} | {tag} | {x[k]} | {y[k]} | {z[k]} | {limit} | {head:.3f}% |')
        if head<15: defects.append(f'{x[0]} {tag} headroom {head:.3f}% below 15%.')
line("\n### Physical violations in diagnostic replay\n")
for idx,vals,bad,sec in replay:
    if bad: line(f"- Course {idx} (zero based) — "+", ".join(bad))
line(f"""
## Reproduction and repair

Run from the repository root on the ARM64 host.

```bash
id={task}
b=authoring/$id/b-controls/r1
sha256sum -c "$b/frozen.sha256"
docker build -t bmebench-b-$id:verify tasks/$id/environment
bash "$b/manual.sh" nop standalone-bypass static archived strong weighted crash shape nan
bash "$b/native.sh"
bash "$b/diagnose.sh"
docker rmi -f bmebench-b-$id:verify || true
```

Fix the exact cap independently of the benchmark difficulty. In the output family, F = 7, R = 7 × 2.3 and cap = 1.65 × 2.3 = 3.7949999999999995. The normalized cap multiplied back into machine units yields 3.795, one float64 step too high. Clip the final command in machine units as the last operation. Keep the no-tolerance comparison.

The counterexample is `weighted.inc` paired with `optimization.inc`. The complete per-course receipts are beside the scripts. The key weakness is that the field profiles also approximate the delivered commands well. A fixed sparse correction suffices even with no anticipation. Test a revised commissioning distribution with more localized nonuniform fluence, moving organ tradeoffs and later restricted windows, then check that a causal solution has feasible reserves and at least 15% margin. Benchmark the full remaining-course solver on the long courses when setting the workload. Preserve the public measurement definitions or publish any changed constraints before regrading.
""")
(a/'B-REPORT.md').write_text('\n'.join(out))
print(json.dumps(dict(status='needs_a_repair',defects=defects),indent=2))
