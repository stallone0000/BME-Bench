from caps import *
import hashlib
runs=['check1','check2','verify1','verify2']
dev,rep,fresh,rep2=map(load,runs)
for one,two in ((dev,rep),(fresh,rep2)):
    assert one['pool']==two['pool'] and one['local']==two['local']
    assert one['reward']==two['reward']=='1.0'
names=['Miss','Artifact','Spike','Boundary','Source','Balanced']
def violations(d):
    for i,values in enumerate(d['local']):
        lim=caps[1 if i in standard else 2]+caps[3]
        yield [n for n,x,y in zip(names,values[:5]+[sum(values[5:])/2],lim) if x>y]
def fmt(nums):
    return ' / '.join(f'{v:.5f}' for v in nums)
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
strong=load(controls[-1])
fails=list(violations(strong))
nfail=sum(len(row)>=2 for row in fails)
assert nfail>=4 and all(Path(n+'.log').read_text().splitlines()[-2]=='0.0' for n in controls)
with open('A-REPORT.md','w') as f:
    def write(*args):
        print(*args,file=f)
    write('''# Round 0 engineering and discrimination record

## Scope and integration

A synthetic intracranial depth-contact review task. The underlying article and pinned tree are mapped in PROVENANCE.md. Academic local use only, subject to the source license. No publication, remote push, clinical inference or distribution performed. This is a first authoring pass. There was no B or C report.

The verified fixed code constructs the original Chebyshev II SOS filter and applies it in both directions with the reversal adapted to the last axis for batches. Every record passes through the retained native HFOThresholdDetector.detect_channel with robust moving energy, gap merging, duration filtering and peak rejection. This determines membership and time origin. The detector and feature modules are both extended in place. Hash checks pin acquisition and require both extensions. The parent loads only fixed source prefixes. The separate pipeline process gets raw and band arrays and writes a numeric result. The optional upstream spectrum helper is available for experimentation. Neither interface checking nor spectrum calculation alone earns credit. These checks establish integration for this benchmark and do not sandbox an adversarial root user.

Each suite has 12 × 1920 attempted 384 ms records at 2 kHz. The retained 256 ms clips carry coherent field pickup, line harmonics, nonstationary colored and muscle noise, spatially varying focal generators, sharp transients and competing resonance. The source waveform must be separated from spike content before estimating spike probability. Conditional errors include every true packet even after a negative call. No input discloses the center, field gains, envelope width or chirp. Separate error ceilings prevent a pooled gain from covering a failed regime. Hard output constraints apply even on rejected clips.

The CPU reference estimates background line interference on flanks, searches a chirped analytic bank, then iterates a joint complex-gain, envelope and phase fit. It compares projected contact fields with focal and damped models, checks spatial phase consistency, removes the packet and evaluates whitened sharp-wave templates. Early pilots showed sensitivity to high-amplitude transients. The final contract groups that regime with the other high-interference records, uses a common worst-case miss score and balanced call-error ceiling, and keeps independent positive and negative probability locks. Pilot seeds including 7491863, 26158019 and 9104281 were excluded from the final unseen check.

## Docker evidence

Native ARM64 CPU using the specified development tag, two cores and two threads per listed library, network disabled, 3 GiB container limit. No GPU request or weights. Rebuild from environment then use the private run script with a log basename and control name or oracle plus optional seed. The independent verifier differs only by the seed literal. Harbor 0.28.0 parsed the final task configuration. Verification used direct Docker invocations. The timing column covers the suite, generation, file transfers, inference subprocesses and scoring. Peak is the container cgroup memory. Both repetitions give identical full-precision pooled and per-regime metrics within each suite.

| Log | Seed | Retained | Seconds | 600 s factor | Peak MiB | Reward |
|---|---:|---:|---:|---:|---:|---:|''')
    for n in runs:
        d=load(n)
        count=sum(int(x.split()[1]) for x in Path(n+'.log').read_text().splitlines() if ' [' in x and x[0].isdigit())
        write(f"| {n} | {317405 if n.startswith('check') else 3908257} | {count} | {d['seconds']:.3f} | {600/d['seconds']:.1f}× | {d['peak']/2**20:.1f} | {d['reward']} |")
    write('''
## Limits and margins

Headroom is 100 × (ceiling − observed) / ceiling. Local rows use the worst observed regime subject to each distinct ceiling. The miss and balanced decision limits are common to all 12 regimes. The five pooled metrics are row-weighted separately on their specified populations. Structural validity, source amplitude, finite values, support, integration and time limits all passed on every run.

| Gate | Axis | Ceiling | Dev | Margin | Calibration replay | Margin |
|---|---|---:|---:|---:|---:|---:|''')
    for i,(v,w,c) in enumerate(zip(metrics(dev),metrics(fresh),caps)):
        for j,(x,y,cap) in enumerate(zip(v,w,c)):
            if i==1 and j==0: continue
            if i==2 and j==0:
                x=max(x,metrics(dev)[1][0])
                y=max(y,metrics(fresh)[1][0])
            label=['Pooled','Standard max','Stress max','All max'][i]
            if i==2 and j==0: label='All max'
            axis=names[j] if i!=3 else names[-1]
            write(f'| {label} | {axis} | {cap:.3f} | {x:.6f} | {head(x,cap):.2f}% | {y:.6f} | {head(y,cap):.2f}% |')
    write('''
## Controls

Order of pooled errors is miss / artifact / spike / boundary / source. The standalone script installs a separate analytic estimator without editing either required module. The static detector uses single-contact peak statistics, raw swing, fixed support and a tapered trace. The strong control uses spatial cancellation, two window scales, seven chirp slopes, sub-bin interpolation, adaptive coherent envelope moments, complex spatial regression, asymmetry, residual multiscale spike detection and probabilistic decisions.

| Control | Reward | Pooled values or reason | Regimes failing any local gate | Regimes failing at least two |
|---|---:|---|---:|---:|''')
    for i,n in enumerate(controls):
        if i<2:
            write(f'| {n} | 0.0 | Unchanged detector detected before scoring | — | — |')
        else:
            d=load(n)
            bad=list(violations(d))
            write(f"| {n} | 0.0 | {fmt(d['pool'])} | {sum(bool(x) for x in bad)} | {sum(len(x)>=2 for x in bad)} |")
    write('''
All four controls passed the interface smoke. The status count uses regimes with at least two failed local axes. The following table reports the strong control against the same local gates as the reference. Full precision values for every run are in the corresponding logs.

| Index | Primary stress | Strong control failed local axes |
|---|---|---|''')
    for i,name in enumerate(['Mixed pickup','Weak focal generator','Line harmonics','Common transient','Sharp deflection','Rapid sweep','Wide focal field','Muscle','Drifting colored background','Weak reversal and interference','Mixed sweep and line','Combined high load']):
        write(f"| {i} | {name} | {', '.join(fails[i]) or 'None'} |")
    write('\nThese are mechanical controls. No frontier agent was run. No claims about clinical performance follow from these synthetic tests.')
    write('''
## Additional check before final tightening

The unchanged estimator also passed twice on a separate suite with seed 9104281 (holdout1 and holdout2). The stress interval ceiling was tightened from 0.205 to 0.199 after that check. The first evaluation on seed 3908257 used this ceiling. Its stress artifact and common balanced rate margins exceeded 24%, so their ceilings were then tightened from 0.288 and 0.129 to 0.281 and 0.122, respectively. The estimator and all five pooled ceilings were frozen throughout these checks. The table reports both complete replays with the stricter grader. Applying the final ceilings to these saved full-precision results gives the following margins. Seed 3908257 was unseen by the estimator and used for local ceiling calibration only.
''')
    extra=load('holdout1')
    assert extra['local']==load('holdout2')['local'] and not any(violations(extra))
    for k,(measure,lim) in enumerate(zip(metrics(extra),caps)):
        idx=1 if k==1 else 0
        write('- '+['Pooled','Standard excluding common miss limit','Stress including worst miss','Worst balanced rate'][k]+' in table order, '+', '.join(f'{head(x,c):.2f}%' for x,c in zip(measure[idx:],lim[idx:])))
    write("""
## Final independent challenge after all thresholds were locked

Two additional fresh Docker runs with seed 61247313 used the exact final ceilings. No oracle or threshold adjustment followed this challenge. The held-out verifier is byte-identical except for the seed. The earlier development and local calibration tables above are kept separately.
""")
    challenge=load('reserved1')
    again=load('reserved2')
    assert challenge['pool']==again['pool'] and challenge['local']==again['local']
    assert all(d['reward']=='1.0' and d['peak']<3*(2**30) and d['seconds']<=120 for d in [dev,rep,fresh,rep2,challenge,again])
    for idx,d in enumerate((challenge,again)):
        write(f"- reserved{idx+1}.log ran in {d['seconds']:.3f} s ({600/d['seconds']:.1f}× timeout headroom), peaked at {d['peak']/2**20:.1f} MiB and earned {d['reward']}.")
    write("\n| Scope | Axis | Limit | Observed | Margin |\n|---|---|---:|---:|---:|")
    for i,(values,lim) in enumerate(zip(metrics(challenge),caps)):
        for j,(v,c) in enumerate(zip(values,lim)):
            if i==1 and j==0: continue
            if i==2 and j==0: v=max(v,metrics(challenge)[1][0])
            axis=names[j] if i!=3 else names[-1]
            scope=['Pooled','Standard max','Stress max','All max'][i] if (i,j)!=(2,0) else 'All max'
            write(f'| {scope} | {axis} | {c:.3f} | {v:.6f} | {head(v,c):.2f}% |')
seed=json.loads(Path('seed_spec.json').read_text())
status=dict(status='ready_for_b',task_id=t.name,subdomain='T07_NRE',stack='neuro-signal',gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['two-pass bandpass and robust interval triggering','focal multichannel oscillation separation','artifact rejection and spike association','signed source and event boundary estimation'],wrong_controls_failed=4,strong_baseline_failed_regimes=nfail)
Path('A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
