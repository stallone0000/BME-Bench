import ast
from pathlib import Path
import re, json
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
seed=json.loads((a/'seed_spec.json').read_text())
text=(t/'tests/verify.py').read_text()
limits=[ast.literal_eval(re.search(k+r' = np.array\((.+?)\)',text)[1]) for k in ['LIMIT','WORST']]
names=['ED radius','Area change','Regional motion','Increment','Patient CE','Phase CE']
jobs=['dev1','dev2','fresh1','fresh2','nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
logs={k:(a/'final-logs'/k).read_text() for k in jobs}
def headline(k):
    m=re.search(r'mean \[(.*?)\] peak \[(.*?)\]',logs[k])
    return [list(map(float,s.split())) for s in m.groups()]
def rows(k):
    return [list(map(float,l.split()[1:7])) for l in logs[k].splitlines() if ' miss ' in l]
def failures(k):
    return [[names[i] for i,v in enumerate(r) if v>limits[1][i]] for r in rows(k)]
def show(vector):
    return ' / '.join(f'{v:.6f}' for v in vector)
for job in jobs:
    assert logs[job].splitlines()[-2]==('1.0' if job in jobs[:4] else '0.0')
for k in ('dev','fresh'):
    assert len(rows(k+'1'))==12 and rows(k+'1')==rows(k+'2')
    assert headline(k+'1')==headline(k+'2')
strong=jobs[-1]
killed=sum(len(x)>=2 for x in failures(strong))
assert killed>=4
main=headline('dev1')
other=headline('fresh1')
r="""# Role A engineering report

## Fit and execution

T11_BHI, neuro-signal, CPU only. The seed flagged a potential GPU need. All executed operators fit comfortably on two CPU cores. The source of record and paper mapping are in PROVENANCE.md. This is an adaptation of the cross-modal inference and contrastive stages. The paired UK Biobank archive and unavailable pretrained weights are unnecessary. The experiment measures reconstruction from simulated ECG, with no implication of diagnostic performance or volumetric EF accuracy.

The private generator samples five latent cardiac factors with independent mechanical scatter. It synthesizes eight independent lead projections of P/QRS/T components and derives the four remaining limb leads. It also maps the factors into a 13-phase mid-slice LV endocardial contour with eight angle-dependent radii, delayed regional shortening, ejection and filling. Raw ECG has 250 Hz sampling, five full R-R intervals, rate adaptation, drift, mains, muscle noise and time-varying contact failures. No waveform or cine is downloaded. Each suite uses 6,144 calibration and 6,144 disjoint query subjects across twelve sites.

The fixed BeatWindows path in gating.py executes the upstream sorted R-to-R patch extraction, inclusive second endpoint and linear interpolation for every interval. It preserves all beats and leads. The two editable stages implement ECGHeartBeatRepresentation.forward and EmbeddingsReduction.project. The fixed interface passes the MRI spatial means to projection. The grader derives both sets of physical features itself and evaluates the upstream symmetric global and local losses. Their forward ASTs match the pinned source. Both are independently binding. A standalone implementation cannot replace either submitted hook. The verifier checks fixed module hashes, copies only two files, runs inference in a separate low-privilege process, sends only calibration labels, receives fixed-size raw floats and checks geometry before loss evaluation. This process separation assumes a trusted host.

The reference measures QRS time scales and fits a local recovery wave jointly across leads with baseline and atrial nuisance terms. It rejects unreliable leads in timing estimation and inconsistent rate-corrected peaks before robust aggregation. Conditional covariance estimates restore missing leads. Calibrated kernel maps separate static size from contraction. A low-dimensional fractional contraction manifold recovers regional delays. A second prediction of absolute displacement reduces dependence on size estimates. The estimated fields must simultaneously maintain phase discrimination and patient geometry.

## Calibration and reproducibility

The initial classical control actually beat the first reference on size. The pilot showed instability in phase and area-change maxima. After improving the reference, development scores were used to tighten all axes. Independent stress seed """+(a/'fresh.seed').read_text().strip()+""" was drawn after freezing the numerical reference. Development uses 274013. Both suites were measured during calibration before final threshold lock. No regime-specific ceilings or seed-specific paths. The private fresh/ tree differs from tests/ only by the root seed. The final two repeats on each suite used the same frozen limits and produced identical printed rows and aggregates within each pair.

Headroom below is 100 × (limit − score) / limit. All six errors are lower-is-better. Maximum means the largest batch score for that axis. Each batch is separately constrained by the corresponding ceiling.

| Statistic | Axis | Limit | Dev | Margin | Stress | Margin |
|---|---|---:|---:|---:|---:|---:|
"""
for j in range(2):
    for i,name in enumerate(names):
        lim=limits[j][i]
        x,y=main[j][i],other[j][i]
        m,h=[100*(1-v/lim) for v in [x,y]]
        assert min(m,h)>=15 and max(m,h)<=24,(name,m,h)
        r+=f'| {["Mean","Maximum"][j]} | {name} | {lim} | {x:.7f} | {m:.2f}% | {y:.7f} | {h:.2f}% |\n'
r+="""
Exactly zero violations on all four runs for finite float type and shape, radius range, sector ED upper bound, cyclic phase and angular differences. These are binary checks without percentage slack. Each repeat returned 1.0. Timing and memory include the main verifier and worker in a container with a 3 GiB hard limit, no swap extension and no GPU. Wall seconds below include Docker startup and teardown with one-second resolution.

| Run | Wall s | Grading loop s | cgroup peak bytes | 600 s / wall |
|---|---:|---:|---:|---:|
"""
for k in jobs[:4]:
    wall=int(re.search(r'wall (\d+)',logs[k])[1])
    elapsed,peak=re.search(r'elapsed ([\d.]+) peak (\d+)',logs[k]).groups()
    assert wall<=120 and int(peak)<3*2**30
    r+=f'| {k} | {wall} | {float(elapsed):.2f} | {peak} | {600/wall:.2f}× |\n'
for k in ('blind1','blind2'):
    logs[k]=(a/'final-logs'/k).read_text()
    assert logs[k].splitlines()[-2]=='1.0'
    wall=int(re.search(r'wall (\d+)',logs[k])[1])
    elapsed,peak=re.search(r'elapsed ([\d.]+) peak (\d+)',logs[k]).groups()
    assert wall<=120 and int(peak)<3*2**30
    r+=f'| {k} | {wall} | {float(elapsed):.2f} | {peak} | {600/wall:.2f}× |\n'
assert rows('blind1')==rows('blind2') and len(rows('blind1'))==12
r+="""
### Additional blind validation after freezing thresholds

Seed """+(a/'blind.seed').read_text().strip()+""" was drawn independently after the threshold lock. Only the root seed changed. Two additional isolated runs used the corrected runner directly, passed every binary check and returned identical printed scores. No further tuning was performed.

| Axis | Mean | Margin | Maximum | Margin |
|---|---:|---:|---:|---:|
"""
for i,name in enumerate(names):
    x,y=[v[i] for v in headline('blind1')]
    m,h=100*(1-x/limits[0][i]),100*(1-y/limits[1][i])
    r+=f'| {name} | {x:.7f} | {m:.2f}% | {y:.7f} | {h:.2f}% |\n'
r+="""
## Wrong controls

Every control ran inside a fresh instance of the same dev image. For completed numerical runs the order is ED radius, area change, regional motion, increment, patient CE, phase CE.

| Control | Reward | Evidence |
|---|---:|---|
| nop | 0.0 | Untouched first hook raises NotImplementedError |
| standalone_bypass | 0.0 | Complete standalone reference passes isolated smoke. Untouched submitted hook fails |
"""
for k in jobs[-2:]:
    mean,worst=headline(k)
    r+=f'| {k} | 0.0 | Pooled {show(mean)}. Worst {show(worst)}. {sum(len(x)>=2 for x in failures(k))}/12 sites miss at least two ceilings |\n'
r+="""
The static control learns subject size by template ridge regression and applies the site's mean fractional motion. The strong solver uses beat filtering, robust median and residual weights, phase and absolute-time views, morphology descriptors and multiple linear plus radial kernels. It selects activation-heavy, recovery-heavy or balanced kernels and regularization separately for ED and motion by exact leave-one-out errors. Predictions span the full cine, with physical clipping. Both numerical controls completed every case with valid geometry.

| Regime | Strong scores | Missed ceilings |
|---|---|---|
"""
sites=['Mixed resting','Fast cycle','Slow cycle','RR variability','Respiratory wander','Muscle noise','Gain and electrical axis','Intermittent contact','Aberrant complexes','Dilated low shortening','Delayed asymmetric contraction','Opposing regional deficit']
for k,(site,vals,bad) in enumerate(zip(sites,rows(strong),failures(strong))):
    r+=f"| {k} {site} | {show(vals)} | {', '.join(bad)} |\n"
r+="""
## Audit trail

Use the authorized ARM64 base and build environment/ under the sole designated dev tag. Private run.sh accepts the run names shown above and writes final-logs/. The image runs offline with two cores and all four requested thread environment variables at two. A temporary log path alias was used only to read the standard reward file during oracle collection. The saved runner reads /logs/verifier/reward.txt directly. The verifier always wrote the standard path. Harbor 0.28.0 parsed the task config. Testing used direct Docker runs. No blind frontier trial was performed. PUBLIC-HANDOFF.md contains the public manifest. Upstream licensing and the distinction between proceedings year and conference year are noted in PROVENANCE.md.
"""
(a/'A-REPORT.md').write_text(r)
status=dict(status='ready_for_b',task_id=a.name,subdomain='T11_BHI',stack='neuro-signal',gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['R-gated multilead ECG interpolation and robust beat reduction','Paired cine spatial pooling and sector motion inference','Bidirectional patient and temporal contrastive scoring'],wrong_controls_failed=4,strong_baseline_failed_regimes=killed)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
