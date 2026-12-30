from pathlib import Path
import json,re
from datetime import datetime as dt
a=Path(__file__).resolve().parent
jobs=a.parents[1]/'synth/b-verify-jobs'
def read(p):
    return json.loads(p.read_text())
def trial(name):
    job=jobs/(a.name+'-'+name)
    path=next(job.glob('*/result.json'))
    obj=read(path)
    print(obj.keys())
    print(obj.get('verifier'))
    assert not obj.get('exception_info') and read(job/'result.json')['stats']['n_errored_trials']==0
    v=obj['verifier']
    sec=(dt.fromisoformat(v['finished_at'])-dt.fromisoformat(v['started_at'])).total_seconds()
    return path.parent/'verifier',sec

oracle,seconds=trial('oracle')
nop,nopseconds=trial('nop')
dirs={'native oracle':oracle,'native nop':nop}
dirs.update({n:a/'b-runs'/n for n in ['nop','standalone','static','round-0','strong','nonfinite','tamper']})
runs={k:read(v/'results.json') for k,v in dirs.items()}
doc=[]
out=doc.append
out('''# Independent review of the revised fMRI archive task

## Native execution and discrimination

Harbor 0.28.0 used Docker on ARM64, with zero exceptions on both native trials. The verification times were %.6f s for oracle and %.6f s for nop. The 600 s timeout gives %.3f times the oracle duration. The internal assessment guard is 570 s.

Each run has twelve equally weighted regimes and one pooled decision. A case passes only if all six limits pass, in addition to interface and physical constraints. A failed entry point or source check fails all remaining cases. A dash means the grader never reached numerical scoring.

| Run | Reward | Cases passed | Cases failed | Individual limits passed /72 | Pooled limits passed /6 | Sampled peak bytes |
|---|---:|---:|---:|---:|---:|---:|'''%(seconds,nopseconds,600/seconds))
for name,run in runs.items():
    path=dirs[name]
    log=''.join(p.read_text() for p in path.glob('*.txt')) if name.startswith('native') else (path/'log').read_text()
    peak=re.search('Observed peak bytes (\\d+)',log)
    cases=run['cases']
    count=run['counts']
    n=sum(6-len(c['failed']) for c in cases[:-1]) if 'scores' in cases[-1] else '–'
    pool=6-len(cases[-1]['failed']) if 'scores' in cases[-1] else '–'
    reward=(path/'reward.txt').read_text().strip()
    out(f"| {name} | {reward} | {count['pass']} | {count['fail']} | {n} | {pool} | {peak[1] if peak else '–'} |")
out('''
The standalone module imports successfully and computes pilot correlations outside the required APIs. The static implementation uses rank-one signs of mean gradients and constant power 0.5. Round-0 is the byte-identical winning solver from b-prior/b-controls/strong. It conditions Gaussian traces on packet means and pilots, constructs centered QR contrasts, and fits normalized factors and bounded powers with two L-BFGS-B stages (200 and 350 iterations). Its likelihood assumes canonical polarity. The new strong control adds a search over all 128 relative sign patterns for each frame parity, followed by up to two sweeps of greedy pair flips using whole-run residuals. Both scales, the scanner and the full chronological encoder enter its objective. Two additional probes return NaNs and alter rotary.py.

## Numerical audit

Margins are 100 × (1 − error / ceiling). Local rows below select the largest oracle error relative to the applicable limit for that axis. Strong and round-0 values use the same regime. All comparisons use full precision.

| Regime | Axis | Oracle | Strong | Round-0 | Ceiling | Oracle margin |
|---|---|---:|---:|---:|---:|---:|''')
o,s,r=[runs[k]['cases'] for k in ('native oracle','strong','round-0')]
def margin(i,k):
    return 100*(1-o[i]['scores'][k]/o[i]['ceilings'][k])
def line(i,k):
    vals=[xs[i]['scores'][k] for xs in (o,s,r)]+[o[i]['ceilings'][k]]
    out('| '+o[i]['family']+' | '+k+' | '+' | '.join(map(repr,vals))+f' | {margin(i,k):.3f}% |')
for k in o[-1]['scores']:
    line(12,k)
    line(min(range(12),key=lambda i:margin(i,k)),k)
out('''
## Reproduction and individual decisions

Run from the benchmark root. Check b-frozen.sha256 from the task tests directory. Run bash authoring/'''+a.name+'''/b-native.sh for the two native jobs. For manual controls, build the task environment with tag bmebench-b-'''+a.name+''':verify and run bash authoring/'''+a.name+'''/b-controls/run.sh nop standalone static round-0 strong nonfinite tamper. Remove the tag after testing. The controls use two CPUs, 3 GiB, no network and disposable containers. Raw scores are in b-runs and the native jobs under synth/b-verify-jobs. Reproduce any row by using its zero-based index in series.generate with a fresh frozen Encoder in eval mode. The seed is 927541 + 167 times the index.

| Index | Regime | Oracle failures | Strong failures | Round-0 failures |
|---:|---|---|---|---|''')
for i,c in enumerate(o):
    out(f"| {i if i<12 else '–'} | {c['family']} | "+' | '.join(', '.join(x[i]['failed']) or 'pass' for x in (o,s,r))+' |')
out('''
## Verification boundary

All nine public hashes matched. No paper, repository or host identifiers were found in the agent-visible material. Docker uses the authorized neuro-signal ARM64 base and inherits root. The public contract specifies both pooled RMS and inclusive individual limits. The three local multipliers use exactly 6W/(5L). No invalid records or unstated clinical restrictions are imposed.

I moved the existing tests aside unopened and froze the independent verifier before inspecting the solution. The twelve simulations cover nominal acquisition, irregular sampling, fast oscillation, slow drift, high leakage, sparse observations, a two-frame retention drop, high activation noise, high background variance, weak motion response, short temporal coherence and a long scan with periodic row losses. They include all allowed widths and packet lengths, smooth signed cross-system coupling, paired polarity changes and noisy pilots. Direct sample correlations supply both clean targets. The verifier independently pools packet scatter and checks rank, PSD, symmetry, diagonals, magnitudes, power bounds, tensor properties and preserved inputs.

Acquisition and canonical re-encoding run a private copy of the frozen scanner and both encoder stages. The preserved source prefixes and fixed files are checked byte for byte. The contract permits other inversion methods, so no candidate-side forward call is required. The operator replay against upstream commit f228c5b1ed92466d2a6ddc8c78f9a354dba9364c gave maximum scan error 1.342e-7, rotary round-trip errors below 9e-16 and directional derivative discrepancy 1.346e-10. See b-runs/upstream.log.

A separate Python process imports submitted modules and forks a fresh child per record. Only fixed-size numerical outputs cross back for scoring. The main container relies on the contractual prohibition on grader access. Polling cgroup memory every 0.1 s can miss brief spikes, and the thread check inspects PyTorch at return. The tests use no GPU or network.
''')
(a/'b-evidence.md').write_text('\n'.join(doc))
