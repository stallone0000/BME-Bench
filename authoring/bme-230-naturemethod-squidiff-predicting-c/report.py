from stats import arr
from pathlib import Path
import json, re
root=Path.cwd()
seed=json.loads(Path('seed_spec.json').read_text())
task=root.parents[1]/'tasks'/root.name
limits=[json.loads(x.split('array(')[1][:-1].replace('[.','[0.').replace(',.',',0.')) for x in (task/'tests/grade.py').read_text().splitlines() if x.startswith(('POOL =','WORST ='))]
titles=['Expression','Phase','Activity','Capture','State']
def log(run):
    return Path(run+'.log').read_text()
def read(run,label):
    return arr(run+'.log',label)
def result(run):
    s=log(run)
    m,t=re.search(r'real\s+(\d+)m([\d.]+)s',s).groups()
    return re.search(r'reward ([01].0)',s)[1],60*int(m)+float(t),int(s.splitlines()[-1])/2**20
strong='strong_competent_baseline'
wrong=['nop','standalone_bypass','decoupled_or_static',strong]
def failed(row,bar):
    return [k for k,v,b in zip(titles,row,bar) if v>b]
oracle=['dev1','dev2','fresh1','fresh2','stress1','stress2']
assert all(result(x)[0]=='1.0' for x in oracle)
assert all(result(x)[0]=='0.0' for x in wrong)
for x in ['dev','fresh','stress']:
    assert read(x+'1','regimes')==read(x+'2','regimes')
nfail=sum(len(failed(x,limits[1]))>=2 for x in read(strong,'regimes'))
assert nfail>=4 and len(failed(read(strong,'means'),limits[0]))>=2
s="""# Round 0 engineering report

## What is measured

The submitted code completes EncoderMLPModel and GaussianDiffusion in the vendored engine. It must use the learned encoder, retain the paired source detail through 12 inversion transitions and produce 11 phase profiles through 13 conditional denoising transitions. On each regime the worker observes calls to encoder.forward, ddim_reverse_sample and ddim_sample. An isolated grader independently constructs the complete atlas using the original protected modules. Its maximum permitted absolute discrepancy is 0.0002. Protected source structure and weights are checked, and separate worker I/O keeps realized labels out of the solver inputs. The worker assumes ordinary benchmark participants and does not isolate hostile code running as root.

Each regime has 288 wells, three labeled lineages, nine visits and 24 transcripts. Early and late two-probe panels measure pooled abundance. The benchmark extends semantic interpolation to recovering the asynchronous trajectories of three lineages observed through the same instrument. The data span three synthetic terminal branches, transient coexpression, depth heterogeneity, marker overlap, kinetic pulses and persistent capture fluctuations. The panel changes at visit 4. Gamma-Poisson count phantoms include library-depth variation and six expression modules. The frozen fit is generated once by train.py. No training, external data, drivers or GPU slot are required at verification. This evaluates reconstruction under an explicit model. It cannot establish clinical efficacy.

The oracle preserves the coupled distribution over 22³ × 3 = 31,944 states per visit. It contracts each transition axis separately, computes emissions in abundance space and smooths across the whole record in blocks of 16 wells. It floors very small relative likelihoods at exp(−165). A separate check in crosscheck.py enumerated 24⁴ paths on a restricted support for three asymmetric observations. Worst absolute cell and mode errors were each below 6e-16. The scored labels come from direct stochastic simulation, independent of the smoother.

## Calibration and replication

Initial broad changing panels were too easy for iterative inference. A pilot using 192 wells and squared phase error failed on a new cohort. The released design increased replication, uses ranked probability score over all phase cut points and mean absolute transcript error, and was frozen before a new independent donor and observation draw. Development seed 82197 and holdout seed 49112783 use the same regime designs, count model and frozen weights. The new draw resamples anchors, priors, phases, activity, capture states and counts. Additional stress seed 112024901 also reduces detector gain by 10% in the four lower-skew designs (generator parameter below 0.60). The two runs of each suite agreed exactly on all 60 losses. Reported headroom is 100 × (limit − measured) / limit. The worst value is the maximum across regimes for that axis.

| Lock | Loss | Limit | Dev | Margin | Fresh | Margin | Stress | Margin |
|---|---|---:|---:|---:|---:|---:|---:|---:|
"""
margins=[]
for i,label in enumerate(['means','maxima']):
    for k,b,d,f,h in zip(titles,limits[i],read('dev1',label),read('fresh1',label),read('stress1',label)):
        md,mf,mh=[100*(1-x/b) for x in [d,f,h]]
        margins.extend([md,mf,mh])
        s+=f'| {label} | {k} | {b} | {d:.7f} | {md:.2f}% | {f:.7f} | {mf:.2f}% | {h:.7f} | {mh:.2f}% |\n'
s+="""
The requested development and independent stress gates use the Dev and Stress columns. A further same-design replication is shown as Fresh. It passed every lock but had wider slack on its nonbinding worst-observation ceilings, including 30.32% on capture, while its five pooled margins stayed in range. The lower-depth stress suite was added specifically to check the sensitivity of these maxima. No scores were dropped and no thresholds changed between the three suites.

All six oracle runs passed every discrete lock, including protected integration, atlas reproduction, finite nonnegative values, valid shapes and probability bounds, and normalization within 1e-5. These binary checks have no relative margin.

## Contract audit

The two clocks and indices, direction of both sampled boundaries, semantic conditioning, seed-independent frozen weights, anchor units, detector response, order of transition and read, pre-visit priors, terminal phase rows and full-record conditioning are fixed in CONTRACT.md. The likelihood and all reported scores use labeled lineages. No tie-breaking or padding enters the score. The single public case checks shapes and numerical domains only.

## Container evidence

run.sh launches the required ARM64 dev image with no network, two CPUs, two threads for each specified runtime and a 3 GiB hard cgroup limit. Times cover the full verifier. Peak memory comes from memory.peak including subprocesses. The timeout ratio uses 600 seconds.

| Run | Reward | Seconds | Timeout ratio | Peak MiB |
|---|---:|---:|---:|---:|
"""
for run in oracle+wrong:
    r,t,m=result(run)
    assert m<=3072 and t<=120
    s+=f'| {run} | {r} | {t:.3f} | {600/t:.1f}× | {m:.1f} |\n'
s+="""
## Control evidence

The untouched starter fails on its missing encoder extension. The independent package completes its own smoke test but leaves the graded upstream tree untouched and fails at that same boundary. The static control runs the full calibrated atlas and propagates the supplied nonstationary priors without assimilating pooled counts. The strong solver performs six bidirectional damped message sweeps with the full joint Poisson emission, exact individual phase/activity transitions, a switching capture chain and a 2% uniform probability hedge. Projecting onto separate chains loses inter-lineage correlations when panels repeat.

| Control pooled losses | Expression | Phase | Activity | Capture | State |
|---|---:|---:|---:|---:|---:|
"""
for x in wrong[2:]:
    s+='| '+x+' | '+' | '.join(f'{y:.7f}' for y in read(x,'means'))+' |\n'
s+=f"""
The strong solver exceeds {len(failed(read(strong,'means'),limits[0]))} pooled ceilings. It fails two or more simultaneous per-regime ceilings in {nfail} regimes. Rows are in generator order. The table names the exact ceilings exceeded.

| Regime | Static | Strong |
|---|---|---|
"""
for j,(x,y) in enumerate(zip(*[read(k,'regimes') for k in wrong[2:]])):
    s+=f"| {j+1} | {', '.join(failed(x,limits[1])) or 'None'} | {', '.join(failed(y,limits[1])) or 'None'} |\n"
s+="""
Full precision scores, failures, wall times and cgroup readings are in the corresponding .log files. Results demonstrate separation from these controls only. No blind frontier-model trial was performed. Keep the license sidecar with the source bundle, as documented in PROVENANCE.md.
"""
print(min(margins),max(margins),nfail)
Path('A-REPORT.md').write_text(s)
