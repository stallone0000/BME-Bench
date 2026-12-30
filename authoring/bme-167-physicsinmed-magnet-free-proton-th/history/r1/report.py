from pathlib import Path
import hashlib,json,sys,subprocess,os
sys.dont_write_bytecode=True
base=Path(__file__).resolve().parent
os.chdir(base)
sys.path.insert(0,str(base/'development/r1'))
from inspect_results import rows,fetch,info,safety
logs=base/'results/r1'
task=base.parents[1]/'tasks'/base.name
controls=['r0_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop']
oracle=['dev1','dev2','fresh1','fresh2']
data={name:fetch(name) for name in oracle+controls}
def failures(d):
    return {x['family'][:2] for x in rows(d) if not x['passed']}
for name,d in data.items():
    assert d['counts']['total']==29
    assert (d['counts']['fail']==0)==(name in oracle)
    assert f"reward {float(name in oracle)}\n" in (logs/(name+'.log')).read_text()
    if name!='nop':
        assert len(rows(d))==12
        assert all(x['errors']['beams']<2e-7 and x['errors']['coords']<1e-9 for x in rows(d))
for n in oracle:
    assert data[n]['summary']['elapsed_sec']<150
    assert max(x['elapsed_sec'] for x in rows(data[n]))<15
    d=data[n]
    for k,v in info(d).items():
        assert all(15<=x<=24 for x in v.values()),(n,k,v)
    assert all(15<=v<=28 for c in rows(d) for v in c['headroom_pct'].values())
def claims(n):
    return [(r['plan_sha256'],r['metrics']) for r in rows(data[n])]
for n in oracle+controls[:-1]:
    previous=json.loads((logs/'before-tightening'/f'{n}.json').read_text())
    assert claims(n)==[(r['plan_sha256'],r['metrics']) for r in rows(previous)],n
subprocess.run(['sha256sum','-c',str(logs/'before-tightening/frozen.sha256')],cwd=task,check=True)
assert claims('dev1')==claims('dev2') and claims('fresh1')==claims('fresh2')
assert all(a!=b for a,b in zip(claims('dev1'),claims('fresh1')))
strong=data[controls[1]]
assert len(failures(strong))>=4
for fam in ('integrity_contract','antibypass_invariants','physics_edge_audit'):
    assert strong['families'][fam]['passed'],fam
assert [r['name'] for r in data['standalone_bypass']['cases'] if not r['passed']]==['upstream_generate_beam_used']
assert claims('standalone_bypass')==claims('dev1')
proof=subprocess.check_output([sys.executable,'verify-replay.py'],text=True)
(logs/'replay-proof.txt').write_text(proof)
subprocess.run([sys.executable,'handoff.py'],check=True)
seed=json.loads((base/'seed_spec.json').read_text())
manifest=''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p.relative_to(task))+'\n' for p in sorted(task.rglob('*')) if p.is_file())
(logs/'task.sha256').write_text(manifest)
individual=[x for n in oracle for r in rows(data[n]) for x in r['headroom_pct'].values()]
margins=[x for n in oracle for v in info(data[n]).values() for x in v.values()]
times=[data[n]['summary']['elapsed_sec'] for n in oracle]
workers=[r['elapsed_sec'] for n in oracle for r in rows(data[n])]
rss=max(data[n]['summary']['max_rss_mib'] for n in oracle)
axes=list(data['dev1']['summary']['means'])
strong_cases=sum(not x['passed'] for x in rows(strong))
status=dict(status='ready_for_b',round=1,task_id=base.name,subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,
            repo_url=seed['repo_url'],commit_sha=seed['head_sha'],architecture='linux/arm64',
            real_system_mechanisms=['Gated stationary-beam repainting with two respiratory observations',
                'Material-frame WED transport, cumulative partial dose and DVH',
                'Quantized integrated fluence and range-dependent heat with exponential cooling'],
            wrong_controls_failed=len(controls),strong_baseline_failed_regimes=len(failures(strong)),strong_baseline_failed_cases=strong_cases,
            rewards={n:float(n in oracle) for n in data},archived_winner_original_reward=1.,deterministic=True,
            oracle_headroom_pct=[min(margins),max(margins)],individual_case_headroom_pct=[min(individual),max(individual)],runtime_headroom=600/max(times),worker_headroom=60/max(workers),
            peak_worker_mib=rss, evidence='results/r1')
def table(headers,entries):
    def row(v):return '| '+' | '.join(map(str,v))+' |'
    return '\n'.join([row(headers),row(['---']*len(headers))]+[row(x) for x in entries])
def outcomes():
    for name,d in data.items():
        s=d['summary']
        yield (name,status['rewards'][name],f"{d['counts']['pass']}/29",sum(x['passed'] for x in rows(d)),len(failures(d)) if rows(d) else '—',s['elapsed_sec'],s['max_rss_mib'])
def margin_rows():
    for name in ('dev1','fresh1'):
        d=data[name]
        for k,v in info(d).items():
            if k!='safety':yield (name,k,*[f"{x:.2f}" for x in v.values()])
def safety_rows():
    for name in ('dev1','fresh1'):
        yield (name,*[f"{x:.2f}" for x in safety(data[name]).values()])
def case_rows():
    for name in ('dev1','fresh1'):
        for r in rows(data[name]):
            yield (name,r['name'],*[f"{r['metrics'][k]:.5f}" for k in axes])
def means():
    for name in ['dev1','fresh1']+controls[:-1]:
        yield (name,*[f"{v:.5f}" for v in data[name]['summary']['means'].values()])
report=f"""# Role A hardening report · Round 1

**Ready for independent Role B review.** The task remains one CPU-only planning problem in T10_TDST. The archived task is unchanged. The test suite in the live package is the Round 1 adaptation of the prior independent verifier. Prior B and C verdicts belong to Round 0.

## What changed

The phantom is rescanned three times. The controller sees two respiratory classifications. A shared initial pass separates into two possible second passes, then four possible third passes for six paths. A schedule contains 140 reservations with four gates and five ranges each. Just 60 reservations execute per path. All 2,800 columns are evaluated at all 270 material sites for all six traces, including alternatives that are mutually exclusive. The scenario order is shuffled. A single common pulse decision at every shared node enforces the information restriction. This is offline policy planning with feedback during execution. The forecasts are available during planning.

Every pass leaves an irreversible dose field. Dose after the first and second passes is scored against the proportional prescription. The controller meters integrated fluence in eighths. A first-order range-shifter heat model carries previous losses through absolute pulse times and across both branch points. The peak is checked at each pulse, so cooling at the end cannot excuse a prior overrun. The objective combines target error, inter-scenario spread, distal tissue, interim dose and heat. Each axis has a pooled bound and a worst-case bound in every regime. Final DVH and tissue peaks apply separately to every path.

The six regimes use a steep wedge, a rib-like absorber with split latencies, a curved target next to heterogeneous tissue, abrupt respiratory drift, long dwell with registration offsets, and a combined field. Variants change orientation, depth, switching and exposure. All seven nodes share the same geometric scoring frame. Each node has a distinct registration and motion history. See PROVENANCE.md for the source mapping and benchmark assumptions. This is a synthetic engineering stress test. Cooling, quantization and acceptance numbers do not describe a validated device.

## Archived trajectory

The original trial is identified in a-controls/r0_winner/source.txt. Two shell writes at events 36 and 52 and the two later patch calls at events 81 and 108 are preserved verbatim. The first extraction with the commands alone passed the archive but differed on two case scores. The final control includes both patches. verify-replay.py compares all four inputs with the captured trace, checks all reported original per-case metrics against an archive replay and verifies that both installations produced identical hashes for the three engine files. See results/r1/replay-proof.txt.

The original optimizer relaxes fluences over alternatives, prunes them by repeated fits, then uses curved swap models with joint bounded refits. It assumes that all reservations fire together. Each live path in Round 1 receives only a subset of those pulses. Its timing and unit transport still pass. **All twelve cases fail target and interim dose criteria even if the pulse-grid violation is ignored.** The verifier retains the physical replay for this diagnosis. The original task scored 1.0 with 28/28, and the hardened task scores 0.0.

## Docker verification

All verification runs used linux/arm64 on DGX Spark with the image bmebench-a-{base.name}:r1, two CPU cores, 4 GiB container memory, one BLAS thread, no network and no GPU. Every run used --rm. Each result has a machine-readable JSON and console log in results/r1. Development uses the shipped seeds. Fresh runs add 51482053 to each seed in a temporary copy of the generator. Development and fresh runs use identical acceptance limits and generation rules. The trial with offset 8519073 in first-oracle passed but showed inadequate reserves on a motion case and two peak doses. The next iteration at offset 19843721 in second-oracle also passed, but motion headroom in aggregate fell to 13.95%. The third iteration at offset 36109157 passed with several individual margins below 15%. This motivated extra active-set searches for tight plans. All three preliminary offsets are excluded from the final validation. The final optimizer was frozen before evaluating the new validation seeds. One worst-of-two target statistic had 24.20% reserve, so I tightened the common regime ceiling from 0.575 to 0.570 Gy. This calibration used the validation result. The solver, seeds, regime definitions, safety limits and all control algorithms remained fixed. The reference optimizer retains its original internal search scale. The before-tightening folder contains the previous limits, frozen file checksums and replay records. The final full runs use the stricter limit and match the same decisions. No failing plan was rescued by a threshold change.

{table(['Run','Reward','Checks','Cases passed / 12','Regimes failing','Seconds','Peak worker MiB'],outcomes())}

* **strong_competent_baseline** models all branches and the full heat history, uses eight starts, coordinate pulse selection with NNLS refits, nonlinear bounded optimization and integer repair including gate and range changes. It chooses its best exact five-axis score across both direct rounding and repaired candidates. It passes all integration and column checks. It misses {strong_cases} cases across {len(failures(strong))} regimes ({', '.join(sorted(failures(strong)))}) and both pooled motion and interim dose.
* **decoupled_or_static** solves the one-third prescription independently at each observation using the relevant scenario ensemble and integer weights. It cannot jointly compensate cumulative delivery errors.
* **standalone_bypass** substitutes an algebraically equivalent independent Gaussian for the required instance kernel. Its schedules and replayed statistics agree with the oracle. Only kernel intervention rejects it.
* **nop** leaves the starter untouched. It fails at the missing methods.

## Reference implementation

The oracle builds overlapping dose forms for live paths, including the two cumulative passes and scenario centering. It refits continuous weights with coupled range and gate exchanges. A separate propagation matrix models heat from all ancestors using the actual selected absolute end times. A high-power loss balances all five objectives. A triangular least-squares search retains candidate integer roundings before discrete single and paired exchanges update both dose and heat. The final selection evaluates rounded plans with peak and DVH safeguards. No regime names, phantom seeds, measured plans or hidden tables are consulted.

The fixed worker masks contributions in a matrix reduction. The verifier independently loops over each trajectory, reconstructs the selected end times from the raw gate and range indices and updates the heat recurrence and cumulative dose. Each case has a plan digest. Both repeated development runs match exactly on every digest and every metric. The two fresh runs independently match as well. All twelve fresh plan digests differ from their development counterparts. The slowest full run took {max(times):.3f} s out of 600 s ({600/max(times):.2f}×), the slowest planning worker {max(workers):.3f} s out of 60 s ({60/max(workers):.2f}×). Peak worker RSS was {rss:.2f} MiB out of 3072.

## Measured results

Pooled statistics use Gy except for normalized heat. The failed controls are included for comparison.

{table(['Run',*axes],means())}

The following percentages use 100 × (1 − measured / ceiling). Each regime row uses the larger of its two unrounded case statistics separately for each axis. The binding pooled, regime and worst safety margins range from {min(margins):.3f}% to {max(margins):.3f}%. Individual case values, including the less demanding member of each pair, have {min(individual):.3f}% to {max(individual):.3f}% reserve against the regime ceilings. All displayed values are rounded after verification.

{table(['Run','Group',*axes],margin_rows())}

Scenario safety reserves use the worst value over the whole suite. Floors use 100 × (measured / floor − 1).

{table(['Run','Target peak','Distal peak','Entrance peak','D95','V95'],safety_rows())}

### Per-case replay

{table(['Run','Case',*axes],case_rows())}

## Reproduction and audits

Run from this private directory. build.sh builds the image. replay-archive.sh replays the archived positive control. validation.sh accepts any of the nine run names above. system-audit.sh re-extracts the five upstream files and checks a hand-computed branching history with sibling exclusion, a nonterminal maximum and changing gate and range. audit.sh repeats the boundary probes and checks sensitivity to deleted endpoint handling, omitted volume factor and ignored latency. Run report.py after the matrix to validate results and regenerate the handoff, hashes, status and report. Remove the temporary image after runs.

The original MIT notice remains in tests/LICENSE. The participant workspace contains the physics port and a one-reservation finite-output smoke test. The engine signatures and prefixes are unchanged. PUBLIC-HANDOFF.md records the current public hashes. results/r1/task.sha256 covers the entire task package.
"""
(base/'A-REPORT.md').write_text(report)
(base/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
print(json.dumps(status,indent=2))
