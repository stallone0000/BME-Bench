from pathlib import Path
from datetime import datetime
import json
b=Path(__file__).resolve().parent
a=b.parents[1]
id=a.name
jobs=Path('synth/b-verify-jobs')
dirs={s:b/s for s in ['bypass','static','archived','strong','replay','conditional','identifier']}
times={}
for s in ['oracle','nop']:
    root=jobs/(id+'-'+s)
    assert json.loads((root/'result.json').read_text())['stats']['n_errored_trials']==0
    dirs[s]=next(root.glob('*/verifier'))
    trial=json.loads((dirs[s].parent/'result.json').read_text())
    assert not trial['exception_info']
    t=trial['verifier']
    times[s]=(datetime.fromisoformat(t['finished_at'])-datetime.fromisoformat(t['started_at'])).total_seconds()
data={s:json.loads((p/'results.json').read_text()) for s,p in dirs.items()}
for variant in ('conditional','identifier','replay'):
    assert data[variant]['cases']==data['oracle']['cases']
assert data['bypass']['stats']['failure']=='fixed source main.cu'
assert len(set((c['family'],c['name']) for c in data['oracle']['cases']))==245
print('''# Role B independent verification

All public digests matched the handoff. The public files contain no paper or local infrastructure identifiers. The only license links refer to Apache. The authorized compbio GPU image inherits root. The public driver uses real sequence conversion, shared emissions, warp shuffles, directional CUDA sweeps and the GPU join. The contract specifies seam ownership, ties, padding and exact aggregate denominators.

## Role C fairness repair

I verified the public handoff and the existing blind verifier manifest before making changes. This repair keeps all workloads, numerical reference code, source digests and scoring thresholds unchanged. I froze the revised verifier before opening the solution. The contract now discloses the build limit and sampled memory rule. The public handoff records its updated digest. The container allocation of 4096 MB is separate from the engine budget.

Source screening now examines only edited text, skips comments and literals, accepts conditional compilation and checks for calls or stream construction instead of rejecting bare names. It remains a lexical check and cannot resolve every C++ name or inactive branch. The conditional and identifier controls separately insert the two audit examples into the planner after installing the oracle. The report script requires both to match all 245 oracle cases and the compiled replacement driver to fail its immutable source digest.

The manifest and replay scripts are in `b-controls/independent2`. Run `harbor.sh` and `run.sh` from the repository root. Follow with `precision.sh`, `framing.sh` and `python3 report.py`. Remove the manual image after replay. Native logs are under `synth/b-verify-jobs` with the task ID followed by -oracle or -nop.

## Hidden checks

Seed 308931 + 173k + p selects each regime k and panel p in zero-based order. Three recombinant groups per panel have shared junctions, shifted arm lengths and repeated candidates. Regimes cover warp edges, short reads, ambiguity, homopolymers, low quality, insertion and deletion bursts, high-confidence discordance, tandem repeats, alternating extremes, sparse N and near-maximum reads. Panels include two-base and 512-base candidates, up to eight reads and 160 haplotypes.

The CPU reference sums forward paths, scatters backward continuation weights with vertical closure before crossing the seam, and independently evaluates every unsplit candidate. Each panel has three mandatory checks covering both directional records and the complete answers. Five exact work ratios apply to each regime and the pool. All 245 checks must pass. Inputs stay valid. Separate framing tests rejected negative and end cuts, short and extra bytes, and NaN records. The private failure_checks.py harness substituted an abort, a sleeping process with a short timeout and a simulated sample one KiB over budget into the frozen runner. All three wrote 245 failed checks and reward 0.0.

The grader hashes the immutable source around editable regions, stages only the five files, rebuilds with nvcc and checks the device run and exact binary framing. The bypass compiled and ran separately before rejection at source validation. Its 245 failures represent unearned checks. Fixed sources and source screening do not sandbox hostile native code.

## Controls and native results

| Run | Pass | Fail | Reward | Failed regimes | Engine seconds | Host peak KiB | GPU sampled MiB |
|---|---:|---:|---:|---:|---:|---:|---:|''')
for s in ['oracle','nop','bypass','static','archived','strong','replay','conditional','identifier']:
    r=data[s]
    c=r['counts']
    reward=float((dirs[s]/'reward.txt').read_text())
    assert reward==float(s in ('oracle','replay','conditional','identifier')) and c['total']==245
    failures=sum(v['fail']>0 for k,v in r['families'].items() if k!='pooled')
    if s in ('strong','archived'):
        assert failures>=2 and all(x['passed'] for x in r['cases'] if 'errors' in x)
    stats=r['stats']
    print('|',s,'|',c['pass'],'|',c['fail'],'|',reward,'|',failures if s!='bypass' else 'blocked','|',round(stats.get('engine_sec',0),4),'|',stats.get('peak_kib','—'),'|',stats.get('gpu_mib','—'),'|')
o=data['oracle']['stats']
print('\n| Oracle resource | Observed | Ceiling | Headroom |')
print('|---|---:|---:|---:|')
for name,value,limit in [('Build seconds',o['build_sec'],240),('Engine seconds',o['engine_sec'],120),('Verification seconds',times['oracle'],600),('Combined KiB',o['peak_kib']+1024*o['gpu_mib'],3145728)]:
    assert value<=.85*limit
    print(f'| {name} | {value:.6f} | {limit} | {1-value/limit:.2%} |')
print(f"""
Harbor 0.28.0 completed both trials with zero exceptions. The Harbor host logged a LiteLLM cost map lookup timeout and used its local fallback. Grading uses no network. Oracle verification took {times['oracle']:.6f} s and nop took {times['nop']:.6f} s. The 600 s timeout gives {600/times['oracle']:.2f}× coverage. The engine cap is 120 s. Manual containers used two CPUs, a 3 GiB memory limit and no network. The oracle precision replay peaked at {(b/'replay/peak').read_text().strip()} cgroup bytes. RSS high-water marks and device process samples check the combined budget, subject to sampling gaps and GPU process visibility.

The static plan uses midpoint cuts with complete kernels. Archived runs the previous winner from b-controls/recheck with its own kernels. Strong extends its shuffled coordinate descent to three frequency exponents and five skew prices, with stronger sorted block waste scoring and correct oracle kernels to isolate planning. Both pass all 180 numerical checks.

## Planning budgets

Worst rows take each implementation's maximum over the twelve regimes. Headroom is one minus oracle divided by ceiling.

| Scope | Metric | Oracle | Strong | Archived | Ceiling | Headroom |
|---|---|---:|---:|---:|---:|---:|""")
for pooled in [True,False]:
    for key in 'LRBSW':
        def worst(s):
            return max((c for c in data[s]['cases'] if c['name']==key and (c['family']=='pooled')==pooled),key=lambda c:c['value'])
        val,st,ar=[worst(s)['value'] for s in ('oracle','strong','archived')]
        lim=worst('oracle')['limit']
        assert val<=.85*lim
        print(f"| {'Pooled' if pooled else 'Worst'} | {key} | {val:.10f} | {st:.10f} | {ar:.10f} | {lim} | {1-val/lim:.2%} |")
w,z=map(float,(b/'replay/errors').read_text().split())
print(f"""
The instrumented oracle replay reproduced every case. Maximum fractions of tolerance consumed were {w:.10g} for raw weights and weighted counts and {z:.10g} for answers. Remaining margins were {1-w:.6%} and {1-z:.6%}.

For a reproducible comparison, regenerate the first five panels with k = 0. The following values use the same generated inputs and exact panel weights.
""")
for s in ['oracle','strong','archived']:
    print('*',s,', '.join(f"{c['name']} = {c['value']:.10f}" for c in data[s]['cases'] if c['family']=='lane_edges' and 'value' in c))
assert times['oracle']<=150 and max(w,z)<.85
(b/'status.tmp').write_text(json.dumps(dict(status='ready_for_c',task_id=id,harbor_oracle_reward=1.0,harbor_nop_reward=0.0,oracle_verify_sec=times['oracle'],total_hidden_cases=245,wrong_controls_failed=5,independent_oracle_verified=True),indent=2)+'\n')
