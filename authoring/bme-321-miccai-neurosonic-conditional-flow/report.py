import json
from pathlib import Path
import sys
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
sys.path.insert(0,str(t/'tests'))
from limits import POOL,WORST
def read(name):
    lines=(a/(name+'.log')).read_text().splitlines()
    d={k:list(map(float,s[1:])) for line in lines if (s:=line.split()) and (k:=s[0]) in ('pool','worst','elapsed')}
    d['cases']=[list(map(float,s.split()[2:])) for s in lines if s.startswith('case ')]
    d['peak']=int(lines[-1])/2**20
    d['reward']=float(lines[-2])
    return d

runs=['dev1','dev2','fresh1','fresh2']
bad=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
logs={k:read(k) for k in runs+bad}
for i in (0,2):
    assert logs[runs[i]]['cases']==logs[runs[i+1]]['cases']
for k in runs+bad:
    assert logs[k]['reward']==int(k in runs) and logs[k]['peak']<3072
    if k in runs:assert logs[k]['elapsed'][0]<=120
labels=['spectral convergence','log distance (dB)','modulation','upper bands','drift (frames)']
text=['''# Role A validation

## Engineering scope

The task covers a 28-channel EEG replacement cap driving an existing neural acoustic decoder. Four latent band responses are dispersed by signed impulse responses and delayed by the same changing cap state that modifies spatial mixing. Spatial interference, missing observations and episodic contact errors confound both. At 32 Hz the suite contains 12 independent 96-second records and 4,718,592 synthesized 4096 Hz audio samples. The controlled voiced excitation tests spectral and temporal reconstruction without a natural-language or intelligibility claim.

The two missing methods sit in the actual model and sampler. The worker must provide bounded float64 sensor responses, drift and virtual EEG. A separate verifier reconstructs the frozen model from hashed source prefixes, driver and numeric checkpoint. The score uses its generated gains and waveform, never a solver-provided audio file. The unchanged MIT notice identifies the organization only. See PROVENANCE.md for the exact source correspondence.

The private 256-frame probe logged 25 model evaluations per generation, spanning 12 corrected intervals and a final prediction. With the correct virtual EEG, gain RMS error was 0.005565. Reversing channel order gave 0.205048. Reversing initial noise changed the output by 0.000590 RMS. Using only one interval changed it by 0.003683 RMS. The 110,628-parameter model is fitted once on synthetic calibration pairs. Verification is deterministic CPU inference. See probe.log and train.log.

## Reference and controls

The reference uses robust weighted regression over a changing lead field, profiles nuisance and source directions out of drift estimation and feeds the estimated drift into a time-varying response inverse. A projected accelerated estimate initializes simultaneous multiband pulse refinement. A banded normal system captures overlapping responses, with soft template constraints and local fallback where the shape prior breaks down.

The strong baseline shares the entire robust spatial solver with the reference. It uses 55 accelerated projected iterations with a matched adjoint, curvature, amplitude and sparsity penalties, followed by posterior shrinkage toward calibrated vowel rays. The static control estimates nominal sources with masked noise weighting and performs a regularized temporal inverse at zero drift. The bypass installs the full reference as an unrelated module. It and the no-op both leave the required entry points missing.

## Mechanical results

Harbor 0.28.0 parsed task.toml. Native ARM64 Docker, no network, 2 CPU quota, four thread environment limits of 2, memory and memory-plus-swap both 3 GiB, no GPU. No runtime training. The seed GPU preference was waived under the CPU exception. The exact image and invocations are in build.log and run.sh. The fresh suite changes only the generator seed from 8193 to 62810513. The two runs per suite have identical per-case score vectors. Peak is the container cgroup high-water mark. Time includes record generation, worker import, inference and scoring.

| Run | Reward | Seconds | Peak MiB | Failed mean axes | Records failing any ceiling | Records failing at least two |
|---|---:|---:|---:|---:|---:|---:|''']
def fails(v,cap):
    return [i for i,(x,c) in enumerate(zip(v,cap)) if x>c]
for k in runs+bad:
    d=logs[k]
    suffix='entry point | — | — |'
    sec='—'
    if 'pool' in d:
        sec="%.2f"%d['elapsed'][0]
        counts=[len(fails(v,WORST)) for v in d['cases']]
        suffix=f"{len(fails(d['pool'],POOL))} | {sum(i>0 for i in counts)} | {sum(i>=2 for i in counts)} |"
    text.append(f"| {k} | {d['reward']} | {sec} | {d['peak']:.2f} | {suffix}")
text.append(f"""
The 600 s verifier budget provides {600/max(logs[k]['elapsed'][0] for k in runs):.2f}× the longest measured reference verification. All four reference runs passed all 12 shape, finiteness, range and frozen-asset checks. Discrete gates have no fractional slack.

## Continuous errors

Headroom is 100 × (ceiling − measured error) / ceiling. Worst is the maximum across records separately for each axis. All comparisons use full precision.

| Lock | Axis | Ceiling | Dev | Margin | Fresh | Margin | Static | Strong |
|---|---|---:|---:|---:|---:|---:|---:|---:|""")
margins=[]
for lock,cap in [('pool',POOL),('worst',WORST)]:
    for i,label in enumerate(labels):
        x,y,b,c=[logs[k][lock][i] for k in ['dev1','fresh1',*bad[2:]]]
        u,v=[100*(1-z/cap[i]) for z in (x,y)]
        margins.extend([u,v])
        text.append(f'| {lock} | {label} | {cap[i]} | {x:.7f} | {u:.2f}% | {y:.7f} | {v:.2f}% | {b:.7f} | {c:.7f} |')
text.append("""
## Strong baseline by regime

| Index | Dominant stress | Failed individual ceilings |
|---|---|---|""")
profiles=['mixed reference','spatial collinearity','broad response','rapid drift','high sensor noise','contact bursts','ocular interference','lead loss','fast articulation','long pauses','mixed faults and collinearity','compound drift, dropout and dispersion']
count=0
for i,row in enumerate(logs[bad[-1]]['cases']):
    miss=fails(row,WORST)
    count+=len(miss)>=2
    text.append(f"| {i} | {profiles[i]} | {', '.join(labels[j] for j in miss) or 'none'} |")
assert count>=4
text.append('\nComplete per-record scores and raw resource readings are retained in the individual run logs. No frontier agent trial was conducted. The controls establish mechanical discrimination only.')
(a/'A-REPORT.md').write_text('\n'.join(text)+'\n')
print('margin range',min(margins),max(margins))
assert min(margins)>=15 and max(margins)<=24
seed=json.loads((a/'seed_spec.json').read_text())
status=dict(status='ready_for_b',task_id=a.name,subdomain='T07_NRE',stack='neuro-signal',gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['drift-dependent EEG lead fields and fractional response latency','multiband cortical response inversion','joint gated attention and clean-state velocity integration','harmonic waveform synthesis and spectral scoring'],wrong_controls_failed=4,strong_baseline_failed_regimes=count)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
