from pathlib import Path
import json, datetime
d=Path(__file__).resolve().parent
a=d.parent
b=a/'b-controls/current'
def read(f):return json.loads(f.read_text())
def harbor(agent):
    trial=next(Path('synth/b-verify-jobs',a.name+'-'+agent).glob('*/result.json'))
    job=read(trial.parents[1]/'result.json')['stats']
    assert job['n_completed_trials']==1 and job['n_errored_trials']==job['n_retries']==0
    res=read(trial)
    assert res['exception_info'] is None and res['reward_valid']
    stamp=lambda k:datetime.datetime.fromisoformat(res['verifier'][k].replace('Z','+00:00'))
    duration=(stamp('finished_at')-stamp('started_at')).total_seconds()
    logs=trial.parent/'verifier'
    reward=float((logs/'reward.txt').read_text())
    scores=read(logs/'results.json')
    assert reward==float(agent=='oracle')==res['verifier_result']['rewards']['reward']
    assert scores['stats']['clips_scored']==36
    assert scores['counts']['total']==len(scores['cases'])==214
    assert all(c['pass'] for c in scores['cases'][:5])
    assert sum('value' in c for c in scores['cases'])==209
    assert len({c['name'] for c in scores['cases']})==214
    assert sum(f['total']==17 for f in scores['families'].values())==12
    assert scores['stats']['peak_kib']<=.85*3*1024**2
    assert scores['stats']['worker_sec']<=.85*500
    if agent=='oracle':
        assert 4*duration<=600 and scores['counts']['fail']==0
    else:
        assert scores['counts']['fail']>0
        assert scores['cases']==read(b/'nop/results.json')['cases']
    print(f"| {agent} | {trial.parent.name} | {reward} | {duration} | {scores['stats']['worker_sec']:.4f} | {scores['stats']['peak_kib']} | 0 |")
    return scores,duration
print("""# Independent optical reconstruction verification

## Native Harbor 0.28.0

| Agent | Trial | Reward | Verification s | Worker s | Sampled KiB | Exceptions |
|---|---|---:|---:|---:|---:|---:|""")
o,seconds=harbor('oracle')
nop,_=harbor('nop')
assert [c['name'] for c in o['cases']]==[c['name'] for c in nop['cases']]
print(f"""
The 600 s timeout is {600/seconds:.2f} times the oracle verification time. Both trials scored 36 clips and all 209 numerical checks. Oracle passed 214/214. Nop passed {nop['counts']['pass']} and failed {nop['counts']['fail']}. Its per-case results matched the independent Docker replay exactly. Both jobs used the main CPU container. The private script independent.jO4aRW/native.sh reproduces them from the repository root.

## B1 repair

The original starter raised NotImplementedError before returning a prediction. The replacement centers green intensity per tile, fills missing values with zero after centering, assigns a uniform tissue gain of six and averages tissue traces. The smoke test now runs unchanged. Protected copies, public hashes and the verifier freeze were refreshed before native replay. The private control installer now replaces marked bodies. The parent records clips_scored after completing the numerical loop. No seeds, limits, model weights or scoring formulas changed. Invalid submissions still stop at the failing check.

## Independence and integration

All nine public hashes matched. Manual review and byte scans found no identifying strings. The authorized ARM64 neuro-signal image inherits root. The contract specifies the temporal endpoints, first-index ties, population normalization, arithmetic means and inclusive limits. I found no scoring ambiguity. I moved the old tests unread to independent.jO4aRW/previous and froze the replacement in independent.jO4aRW/frozen.sha256 before oracle access. The private provenance record subsequently confirmed the upstream spatial gate and quantized encoder and decoder.

The isolated worker loads both submitted source files directly, with immutable measurement buffers and a calibration check. The parent checks SHA-256 outside the allowed bodies and on the fixed files, regenerates every clip, and independently evaluates the spatial convolution, sigmoid, codebook, decoder and seven FFT windows. Only numeric buffers cross the pipe. Failure to complete the interface stops scoring. A 500 s deadline and a sampled 3 GiB aggregate RSS limit cover inference. Sampling can miss brief spikes or double-count shared pages. The verifier is designed for interface enforcement and is not a security sandbox against container root.

## Hidden workloads

Three clips per family contribute equally to the 36-clip pooled means. Each family has twelve individual extrema checks and five mean limits. Five pooled limits and five integration and inference checks give 214 mandatory checks. No invalid acquisitions are required. A separate negative control returns incorrect array shapes.

The seeded targets use varying pulse phase, harmonics and respiratory modulation. Before freezing, I screened intrinsic codec errors on clean and perturbed targets using only the public instrument. The generator combines baseline reflectance, achromatic motion, quadratic illumination, local drift, per-tile reflected color, causal sensor persistence, intensity mixing, signal-dependent noise and 12-bit rounding. Dropout occurs after persistence. The profiles cover respiratory modulation, slow and rapid rhythms, acceleration, changing persistence, mixed quadratic light, coherent color motion, passive patch shadows, saturating glare, weak tissue, burst loss and combined stress.

## Discrimination

| Control | Pass | Fail | Reward | Failed families including pooled and interface |
|---|---:|---:|---:|---|""")
for mode in ['nop','standalone','static','strong','bad','winner','robust','author_control','archive']:
    f=b/mode
    x=read(f/'results.json')
    names=', '.join(k for k,v in x['families'].items() if v['fail'])
    print(f"| {mode} | {x['counts']['pass']} | {x['counts']['fail']} | {(f/'reward.txt').read_text().strip()} | {names or 'none'} |")
    if mode!='archive':
        assert float((f/'reward.txt').read_text())==0 and x['counts']['fail']>0
    if mode in ('strong','winner'):
        assert sum(v['fail']>0 for k,v in x['families'].items() if k!='pooled')>=2
    if mode=='strong':s=x
print("""
The four required controls are the starter, a compilable standalone green-channel replacement, a constant-map green-channel implementation, and an independent classical estimator. The latter separates optical directions, masks reflections, projects out slow cosine modes, alternates reference-field regression with color removal and rank-one fitting, inverts persistence and smooths the waveform. The archived 49/49 winning classical strategy is winner. Robust is the subsequent B control. Author_control is the supplied classical comparison. Archive is a separate pre-repair full oracle with the same specialized timing search as the current oracle. It also passed this suite. These fixtures therefore do not reproduce the previous oracle's curvature failure.

From the repository root build the environment under the specified verification tag and run the scripts in b-controls/current with Bash. Use run.sh with arguments nop standalone static strong bad winner robust, then author.sh and archive.sh. Full case values are in each control's results.json. For a specific counterexample, inspect glare/0/peak_map in strong/results.json. Its target seed is 211 with exposure key (12289, 8, 0).

## Measured errors

Regime and individual rows take the maximum for each method independently. Headroom uses the ceiling as denominator. Values below are unrounded Python float representations. Full per-case records remain in the Harbor verifier directory and control logs.

| Scope | Error | Oracle | Strong | Ceiling | Oracle headroom |
|---|---|---:|---:|---:|---:|""")
for scope,depth in [('pooled',1),('regime',1),('individual',2)]:
    def selected(x):
        return [z for z in x['cases'] if z['name'].count('/')==depth and (z['family']=='pooled')==(scope=='pooled')]
    for axis in sorted({z['name'].split('/')[-1] for z in selected(o)}):
        def worst(x):return max((z['value'],z['ceiling']) for z in selected(x) if z['name'].endswith('/'+axis))
        v,c=worst(o)
        print(f'| {scope} | {axis} | {v} | {worst(s)[0]} | {c} | {100*(1-v/c):.3f}% |')
        assert v<=.85*c
