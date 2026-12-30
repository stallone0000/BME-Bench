from pathlib import Path
import re, json, ast
base = Path(__file__).resolve().parent
a = base.parents[1]
task = a.parents[1]/'tasks'/a.name
folder = base/'ready'
def get(run):
    return json.loads((folder/run/'results.json').read_text())
def reward(run):
    return float((folder/run/'reward.txt').read_text())
def timing(run):
    log = (folder/(run+'.log')).read_text()
    m,s = re.search(r'real\s+(\d+)m([\d.]+)s',log).groups()
    return round(60*int(m)+float(s),3),int(re.search('peak_bytes (\\d+)',log)[1])
def limits(path):
    return ast.literal_eval(path.read_text().split('limits = np.array(')[1].split(')')[0])
new = limits(task/'tests/metrics.py')
old = limits(base/'frozen-metrics.py')
assert all(x<=y for i,j in zip(new,old) for x,y in zip(i,j))
contract = (task/'environment/CONTRACT.md').read_text()
assert list(zip(*new)) == [tuple(map(float,line.split('|')[2:4])) for line in contract.splitlines() if re.match(r'^\| [A-Z].*?\| 0\.',line)]
runs = ['dev','fresh','holdout','blind','unseen','check']
controls = ['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
names = list(get('dev1')['cases'][-1]['metrics'])
def rows(run):
    return get(run)['cases'][12:]
def errs(run,scope):
    cases=rows(run)
    return [max(x['metrics'][k] for x in (cases[:-1] if scope else cases[-1:])) for k in names]
out = []
def table(columns,values):
    out.append('| '+' | '.join(columns)+' |')
    out.append('|'+'---|'*len(columns))
    for row in values:
        out.append('| '+' | '.join(map(str,row))+' |')
    out.append('')
out.append("""# Role A repair of bidirectional brain MRI registration

## Resolution

The former fit had substantial local curvature error even at low landmark error. The reference now estimates a stationary velocity using a covariance over long spatial wavelengths. A constant covariance term supports translation. Radial sinc functions represent direction-averaged spatial modes on the normalized field of view. The mean physical extent sets their scale in mm. Gauss–Legendre quadrature and separable interpolation keep the solve small and avoid forcing a zero normal derivative at each face.

The estimator compares relative high-frequency energy within each brain. With a large sharpness mismatch it smooths the sharper acquisition before feature extraction and gives more weight to long wavelengths. Low-intensity halos reduce the reliability of binary outlines. For these images the fit relies more heavily on local texture and uses a narrower robust residual scale. Each stage jointly estimates correspondence and regularized motion with symmetric half-time warps. No label, case index, seed, reference field or other pair is available to the estimator.

The four repaired bending errors are below both the old release guards and the new ones. The final column uses the new ceiling. All margins equal 100 × (1 − error / ceiling).""")
prev=[.5633041253057071,.5819225833640088,.6085329417564229,.4479557867995698]
values=[]
for i,before in zip([0,7,9,-1],prev):
    v=rows('dev1')[i]['metrics']['bending']
    scope=int(i>=0)
    values.append(['pool' if i<0 else i,before,f'{v:.10f}',round(old[scope][-1]*.85,6),f'{100*(1-v/old[scope][-1]):.3f}%',f'{100*(1-v/new[scope][-1]):.3f}%'])
table(['Pair','Before','After','Old guard','Old margin','Release margin'],values)
out.append("""## Execution and scoring

The ARM64 imaging base runs on CPU with no accelerator reservation. The upstream SpatialTransformer performs trilinear image and vector pulls, including in the midpoint updates. The corrected center alignment and border extension are exercised through both gradients. The unchanged VecInt integrates both signs with seven self-compositions after physical units are converted to voxel units. The parent independently checks the fields before calculating any clinical scores. The reference uses deterministic inference without training or external files. PROVENANCE.md records the manuscript and source locations.

Each suite contains twelve distinct pairs across six acquisition families and twelve sampling grids. Anisotropy, contrast reversal, bias, blur with noise, focal intensity change and ghosting interact with independent material motion and bilateral anatomy. A SciPy reference generates true maps in both directions. Physical distances, transported labels, log-volume, corrected round trips and axial curvature all use the same maps. These engineering tests provide no clinical validation.

All five frozen hashes matched before the repair. Only the two threshold rows changed in the verifier. Eleven ceilings tightened and the per-pair bending ceiling stayed fixed. The contract now explicitly requires exact repeatability. The original optimizer, contract and metrics file are retained in evidence/r3.

Development uses the unchanged Role B seeds. The fresh and holdout streams were used to check the estimator and set common limits. The first additional stream (blind) revealed a focal-change failure at pair 4. The initial error was 0.403129 for volume and 0.575947 for bending. Those runs remain in evidence/r3/release. When the intermediate field has small axial second differences, the final fit now favors long waves and reduces the weight of the contour. The next trial used a provisional per-pair volume ceiling of 0.420. The unseen stream was introduced after this change. Applying the adjustment to every smooth field raised the development anisotropic cycle error to 0.002537 mm. The final solver requires a coherent residual in the shared foreground before strengthening this prior.

The check stream was added after freezing the solver. All pairs passed the provisional reward checks. Pair 9 of that stream reached 0.036425 overlap error and 0.360055 volume error, leaving less than 15% against provisional ceilings of 0.0415 and 0.420. The released values are 0.045 and 0.445, both tighter than the original limits. Thresholds use the most demanding observation across the six streams. The check stream is independent of solver tuning and contributes to threshold calibration. No seeds were removed. The seed columns give the base image and landmark seeds. The increments remain 137 per pair and two per pair plus direction, respectively.
""")
values=[]
for run,seeds in zip(runs,[(83571,745),(320057,7783),(920481,28131),(564197,9311),(1860493,61751),(701983,90197)]):
    one,two=run+'1',run+'2'
    assert get(one)['cases']==get(two)['cases']
    for r in (one,two):
        pilot=json.loads((base/'verified'/r/'results.json').read_text())
        assert get(r)['cases']==pilot['cases']
        assert timing(r)[1] < 3*1024**3
    for r in (one,two):
        assert reward(r)==1 and get(r)['counts']['pass']==25
    t,p=zip(*map(timing,[one,two]))
    values.append([run,*seeds,'25/25 twice',*t,max(p),f"{min(c['minimum'] for c in rows(one)[:-1]):.7f}"])
table(['Suite','Images','Landmarks','Passed','Run 1 s','Run 2 s','Peak bytes','Min determinant'],values)
worst=max(timing(r+str(i))[0] for r in runs for i in (1,2))
out.append(f"""The 600 s timeout provides {600/worst:.2f}× the longest release run. All 25 records matched exactly across consecutive containers and against the provisional runs. The first velocity and both fields also matched exactly on repeated inference within each run. Six pull and derivative checks and six integration checks passed in each run. The float32 and float64 scaled tolerances were 5e−5 and 1e−9. All eleven determinants were positive throughout both interiors for every pair. There were no folds. The hard gates have no percentage slack.

## Quantitative release checks

A pair guard and a pooled guard apply simultaneously on each axis. The case row uses the highest error independently on each axis. Each suite cell contains error and headroom. The last column uses the most demanding observation across suites. Individual easier pairs can have larger margins.
""")
values=[]
for j,k in enumerate(names):
    for scope in (0,1):
        vs=[errs(r+'1',scope)[j] for r in runs]
        cap=new[scope][j]
        margins=[100*(1-x/cap) for x in vs]
        values.append([k,'case' if scope else 'pool',old[scope][j],cap,*[f'{x:.7f} ({m:.2f}%)' for x,m in zip(vs,margins)],f'{min(margins):.2f}%'])
        print(k,scope,margins)
table(['Error','Scope','Before','Limit',*runs,'Binding'],values)
out.append("""## Negative controls

The starter and standalone bypass keep the original workspace classes untouched. The standalone control also runs its own corrected multiscale implementation on a private pair, outside the required path. The static control fixes the sampler and estimates physical centroid translation. The strong control fixes sampling and uses normalized local contrast and mask channels, centroid pose, three levels with 70 symmetric updates, fluid and diffusion smoothing, and a determinant safeguard. Its registration is evaluated through the same worker and source integrator as the reference.
""")
values=[]
for r in controls:
    result=get(r)
    assert reward(r)==0 and not result['error'] and result['counts']['total']==25
    bad=[x['id'] for x in rows(r)[:-1] if not x['passed']]
    hits=[sum(c['metrics'][k]>new[1][j] for c in rows(r)[:-1]) for j,k in enumerate(names)]
    multi=sum(sum(c['metrics'][k]>new[1][j] for j,k in enumerate(names))>=2 for c in rows(r)[:-1])
    values.append([r,result['counts']['pass'],result['counts']['fail'],len(bad),multi,*hits,reward(r)])
table(['Control','Pass','Fail','Pairs failed','Pairs failing ≥2',*names,'Reward'],values)
assert multi>=4
strong=controls[-1]
out.append('Strong control errors and failures by pair. The final row uses the pooled limits.\n')
values=[]
for c in rows(strong):
    scores=[c['metrics'][k] for k in names]
    failed=[k for k,v,cap in zip(names,scores,new[int(c['id']!='pool')]) if v>cap]
    values.append([c['id'],c['family'],*[f'{x:.6f}' for x in scores],', '.join(failed)])
table(['Pair','Family',*names,'Misses'],values)
out.append("""## Reproduction

From the repository root, use the commands below. The run script copies the tests into each disposable, offline two-CPU container with RAM and swap combined capped at 3 GiB. Only the two seed bases change on alternate suites. All final oracle and control records are in evidence/r3/ready. The directory evidence/r3/verified contains the same solver run with provisional limits. The controls mount only a-controls and the tests. Both the image and all verifier files were identical for controls and release runs. The separate archived verifier uses its own historical contract and limits. The low-signal branch passed the archived verifier in evidence/r3/release/archive. That optional historical test took 122.069 s under shared load. The current verifier timings are shown above. The public handoff covers all eight visible files. No extra fixture, attribution beyond the organizational license, or private artifact ships in the image.

```bash
id="""+a.name+"""
r=authoring/$id/evidence/r3
sha256sum -c "$r/current.sha256"
docker build -t bmebench-a-$id:dev tasks/$id/environment
bash "$r/run.sh" replay dev1 dev2 fresh1 fresh2 holdout1 holdout2 blind1 blind2 unseen1 unseen2 check1 check2
bash "$r/run.sh" replay nop standalone_bypass decoupled_or_static strong_competent_baseline
docker rmi -f bmebench-a-$id:dev
```
""")
(base/'draft.md').write_text('\n'.join(out))
for scope in range(2):
    for j,k in enumerate(names):
        m=1-max(errs(r+'1',scope)[j] for r in runs)/new[scope][j]
        assert .15<=m<=.24,(k,m)
assert worst<=120
(a/'A-REPORT.md').write_text((base/'draft.md').read_text())
seed=json.loads((a/'seed_spec.json').read_text())
status={k:seed[k] for k in ['task_id','subdomain','stack','repo_url']}
status.update(status='ready_for_b',gpu_required=False,commit_sha=seed['head_sha'],
    real_system_mechanisms=['Resolution-aware symmetric multiscale brain MRI registration with a spatial covariance prior',
    'Differentiable trilinear pulls and bidirectional stationary velocity integration',
    'Landmark and bilateral label transport with physical surface errors',
    'Tetrahedral orientation, log-volume, physical bending and inverse consistency checks'],
    wrong_controls_failed=len(controls),strong_baseline_failed_regimes=len(bad))
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
