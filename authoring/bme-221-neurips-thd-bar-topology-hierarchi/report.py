from pathlib import Path
import json,re
root = Path(__file__).resolve().parent
seed = json.loads((root/'seed_spec.json').read_text())
pool=[18.15,9.42,10.84,.46,.187]
peak=[21.95,11.15,12.5,.534,.231]
cols=['Waveform','Local contrast','Rhythm amplitude','Token Brier','Outage Brier']
def read(key):
    lines=(root/'final'/(key+'.log')).read_text().splitlines()
    def get(label):
        return next((line.split()[1:] for line in lines if line.startswith(label+' ')),[])
    scores=[list(map(float,get(str(i))[:5])) for i in range(12)]
    time=re.search(r'real\s+(\d+)m([\d.]+)s','\n'.join(lines))
    sec=int(time[1])*60+float(time[2])
    assert int(lines[-1]) <= 3*2**30
    return scores, list(map(float,get('pool'))),list(map(float,get('max'))),float(get('reward')[0]),sec,int(lines[-1])
def vector(row):
    return ' / '.join('%.6f'%x for x in row) or 'No response'
dev,fresh=read('dev1'),read('fresh1')
report = """# Round 0 engineering report

## Scope and execution

The cap has 90 electrodes and 142 categorical sources across five spatial scales. The receiver reconstructs clean EEG at 200 Hz with three quadrature rhythm pairs per second. It must track shared pickup and preserve spatial contrast and amplitude through contact noise and whole-bank interruptions. The task extends the source paper to causal inference with known transition and calibration data. The recordings are synthetic. There is no diagnostic target, clinical certification or pretrained checkpoint.

The immutable cap file retains the original channel list, nested group data and flattening utilities. The encoder lives in the trimmed quantizer module. The reference changes its forward method. For both the hidden physical generator and scoring, the trusted receiver uses the original expand_chans_by_copy and Phi.forward in the adapted decode path. The regional loss uses the original group_chans_by_mean. Thus a solver has no direct waveform submission channel. The retained convolution has a zero bias, two zero side taps and a calibrated center matrix. Its output participates in every packet. See PROVENANCE.md for source-level attribution and adaptations.

The verifier checks the fixed source digest, package initializer and starter state. Its trusted process only loads the checked receiver prefix and geometry. A separate process receives a packet and must return two fixed-size arrays before delivery of the next packet. No truth labels cross that boundary. Harbor runs both processes in one container. The protocol assumes the solver respects the stated prohibition on test access and tampering. Shape, dtype, finiteness, simplex, amplitude range and bounds on the pair norm are binary gates. The two-sided physical bound follows from convexity of the norm and the triangle inequality.

## Inference and stress tests

The reference marginalizes the discrete residual code paths with conditional likelihoods in the supplied bank. Exact subtree elimination leaves a joint temporal distribution over 1,875 combinations of pickup, global state and three zone states. The downward pass recovers node marginals and expected amplitudes from joint path probabilities. A single best token reconstruction is suboptimal for both squared errors and calibrated probabilities. check_math.py separately compared the temporal transition against a dense joint matrix and the measured path against 9,375 enumerated states at absolute tolerance 1e-12 or tighter. See final/algebra.log.

Each suite has 12 regimes × 5 independently calibrated subjects × 28 consecutive seconds. The generator varies dominant bands, frequency triplets, relative response, burst duty, contact noise, pickup, missing fraction and temporal persistence. Pickup can reverse polarity and move, channel order changes, leads drop and an amplifier bank periodically goes silent. Regime definitions are in tests/phantom.py. The fifth metric integrates missed-zone Brier loss over the conditional transition given hidden history and current root. This reduces variance from unobserved draws. During development a single subject per regime proved too sensitive to individual gains. Averaging five subjects within each regime stabilized the worst-regime gate. A memoryless filter also motivated the explicit outage score.

## Validation

The ARM64 image was built offline from the specified base with no added dependencies. CPU inference fits the limits, so no GPU or custom compose file is required. The exact tag, --rm, two CPUs, 3 GiB cgroup cap, disabled network and four thread bounds are in run.sh. Dev uses the shipped tests unchanged. Fresh changes only the base entropy from 218502 to 9234471 in a temporary copy. Both use seed increments of 1000003 per subject with a separate regime coordinate. Per-regime values repeated exactly across consecutive runs. Logs in final/ record unrounded numbers, process time and cgroup peak bytes. The 600 s timeout is independent of score.

| Suite | Reward | Seconds | Timeout factor | Peak MiB |
|---|---:|---:|---:|---:|
"""
for key in ('dev1','dev2','fresh1','fresh2'):
    d=read(key)
    assert d[:3]==(dev if key.startswith('dev') else fresh)[:3] and d[3]==1 and d[4]<=120
    report+=f'| {key} | {d[3]} | {d[4]:.3f} | {600/d[4]:.2f}× | {d[5]/2**20:.2f} |\n'
report+="""
Headroom is 100 × (ceiling − loss) / ceiling. For the second lock the table uses the maximum of the 12 regime losses on each axis. Discrete validity and safety checks must all pass and carry no slack.

| Axis | Lock | Limit | Dev | Margin | Fresh | Margin |
|---|---|---:|---:|---:|---:|---:|
"""
for k,limits in enumerate([pool,peak],1):
    for j,(c,b) in enumerate(zip(cols,limits)):
        x,y=dev[k][j],fresh[k][j]
        a,z=[100*(1-v/b) for v in (x,y)]
        print(c,k,round(a,2),round(z,2))
        assert min(a,z)>=15 and max(a,z)<=24
        report+=f'| {c} | {"Pool" if k==1 else "Worst"} | {b} | {x:.6f} | {a:.2f}% | {y:.6f} | {z:.2f}% |\n'
report+="""
## Mechanical controls

The static encoder uses multilevel nearest residual codes with zero filling. The independent waveform denoiser projects, whitens and shrinks singular values outside the required entry point. The strong control is an exact causal joint MAP sequence decoder with full max-sum transitions, field likelihoods, subtree traceback and matching physical band readings. It keeps every joint temporal state. The extra memoryless control retains full within-packet soft inference but resets its temporal belief. The first two controls fail the integration gate. Quantitative columns below follow the five-axis order above. Counts use only individual-regime ceilings.

| Control | Reward | Pooled scores | Regimes failing ≥1 / ≥2 axes |
|---|---:|---|---|
"""
for key in ['nop','standalone_bypass','decoupled_or_static','memoryless','strong_competent_baseline']:
    d=read(key)
    assert d[3]==0
    hits=[sum(x>b for x,b in zip(r,peak)) for r in d[0] if r]
    n=sum(h>=2 for h in hits)
    counts=f'{sum(h>=1 for h in hits)} / {n}' if hits else 'Integration gate'
    report+=f'| {key} | {d[3]} | {vector(d[1])} | {counts} |\n'
assert n>=4 and sum(x>b for x,b in zip(d[1],pool))>=2
report+="""
| Regime | Strong control scores | Failed individual axes |
|---|---|---|
"""
for i,row in enumerate(d[0]):
    report+=f'| {i} | {vector(row)} | '+', '.join(c for c,v,b in zip(cols,row,peak) if v>b)+' |\n'
(root/'A-REPORT.md').write_text(report)
status=dict(status='ready_for_b',task_id=root.name,subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['five-level residual EEG dequantization','causal scale and time inference','spatial pickup and lead loss','quadrature waveform and amplitude recovery'],wrong_controls_failed=5,strong_baseline_failed_regimes=n)
(root/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
