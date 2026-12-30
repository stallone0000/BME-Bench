from pathlib import Path
from datetime import datetime
import json
b=Path(__file__).resolve().parent
a=b.parents[1]
id=a.name
jobs=Path('synth/b-verify-jobs')
dirs={s:b/s for s in ['bypass','static','archived','strong','replay']}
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
assert data['replay']['cases']==data['oracle']['cases']
print('''# Role B independent verification

All public digests matched the handoff. The public files contain no paper or local infrastructure identifiers. The only license links refer to Apache. The authorized compbio GPU image inherits root. The public driver uses real sequence conversion, shared emissions, warp shuffles, directional CUDA sweeps and the GPU join. The contract specifies seam ownership, ties, padding and exact aggregate denominators.

I moved the previous verifier aside unread and froze the replacement before inspecting the solution. The manifest and replay scripts are in `b-controls/independent2`. Run `harbor.sh` and `run.sh` from the repository root. The latter builds the manual image used by `precision.sh`. Native logs are under `synth/b-verify-jobs` with the task ID followed by -oracle or -nop.

## Hidden checks

Seed 308931 + 173k + p selects each regime k and panel p in zero-based order. Three recombinant groups per panel have shared junctions, shifted arm lengths and repeated candidates. Regimes cover warp edges, short reads, ambiguity, homopolymers, low quality, insertion and deletion bursts, high-confidence discordance, tandem repeats, alternating extremes, sparse N and near-maximum reads. Panels include two-base and 512-base candidates, up to eight reads and 160 haplotypes.

The CPU reference sums forward paths, scatters backward continuation weights with vertical closure before crossing the seam, and independently evaluates every unsplit candidate. Each panel has three mandatory checks covering both directional records and the complete answers. Five exact work ratios apply to each regime and the pool. All 245 checks must pass. Inputs stay valid. Separate framing tests rejected negative and end cuts, short and extra bytes, and NaN records.

The grader hashes the immutable source around editable regions, stages only the five files, rebuilds with nvcc and checks the device run and exact binary framing. The bypass compiled and ran separately before rejection at source validation. Its 245 failures represent unearned checks. Fixed sources and source screening do not sandbox hostile native code.

## Controls and native results

| Run | Pass | Fail | Reward | Failed regimes | Engine seconds | Host peak KiB | GPU sampled MiB |
|---|---:|---:|---:|---:|---:|---:|---:|''')
for s in ['oracle','nop','bypass','static','archived','strong','replay']:
    r=data[s]
    c=r['counts']
    reward=float((dirs[s]/'reward.txt').read_text())
    assert reward==float(s in ('oracle','replay')) and c['total']==245
    failures=sum(v['fail']>0 for k,v in r['families'].items() if k!='pooled')
    if s in ('strong','archived'):
        assert failures>=2 and all(x['passed'] for x in r['cases'] if 'errors' in x)
    stats=r['stats']
    print('|',s,'|',c['pass'],'|',c['fail'],'|',reward,'|',failures if s!='bypass' else 'blocked','|',round(stats.get('engine_sec',0),4),'|',stats.get('peak_kib','—'),'|',stats.get('gpu_mib','—'),'|')
print(f"""
Harbor 0.28.0 completed both trials with zero exceptions. Oracle verification took {times['oracle']:.6f} s and nop took {times['nop']:.6f} s. The 600 s timeout gives {600/times['oracle']:.2f}× coverage. The engine cap is 120 s. Manual containers used two CPUs, a 3 GiB memory limit and no network. The oracle precision replay peaked at {(b/'replay/peak').read_text().strip()} cgroup bytes. RSS high-water marks and device process samples check the combined budget, subject to sampling gaps and GPU process visibility.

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
