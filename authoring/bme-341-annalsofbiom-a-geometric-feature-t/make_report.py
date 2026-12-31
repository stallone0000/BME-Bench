from audit import *
from pathlib import Path
import json
import hashlib
import re

def ident(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def row(d):
    metrics=group(d)
    if not read(d)['passed'] or Path(d,'reward.txt').read_text().strip()!='1.0':
        raise ValueError(d)
    return metrics
def time_rss(d):
    s=Path(d,'run.log').read_text()
    t,k=re.search(r'seconds (\S+) peak KiB sum (\d+)',s).groups()
    return float(t),int(k)/1024
def table(t, h, rows):
    t.append('| '+' | '.join(h)+' |')
    t.append('|'+'---|'*len(h))
    for r in rows:
        t.append('| '+' | '.join(map(str,r))+' |')
    t.append('')
s=json.load(open('seed_spec.json'))
t=['''# Role A engineering report

## System and grounding

The challenge estimates an atrial leaflet's material positions at mid-systole relative to a known mid-diastolic reference. A continuous chart drives independently sampled segmentation and material observations. It does not supply FE labels to the solver. The extrapolation to noisy tracking measurements is a benchmark design choice. These are kinematic tests of inference and shell mechanics, with no patient outcome claims. See PROVENANCE.md for the paper, commit and equation map.

The registered template is already fitted in MD. Only the suffix of surface_mesh_analysis/registration.py is editable. The verifier checks the prefix and shell module hashes and executes their actual source in the parent. Each first-stage estimate determines an intermediate point-set posterior with local distance decay. The engine chooses 48 segmentation samples per material vertex and sends their coordinates and ownership to the refinement hook. The worker never receives full cloud access or truth. Shell evaluation uses VTK matching topology and the original shape functions, Jacobians, local basis map, nodal tensor averaging and tangent-plane eigensystem. The adapted triangle quadrature uses one centroid because all three original quadrature sites have identical gradients. The maximum absolute difference from the original VTK implementation was 5.55e-16 over 12 meshes at independent seed 431 (compare.py). All calculations use CPU float64.

The parent constructs exact truth and prediction surfaces on the same connectivity. Projected orientation, bounded area change, nonintersection of disjoint boundary segments and first-stage material accuracy apply to **every** case. Projected area and actual 3D areal strain are different quantities. Surface fit alone cannot determine tangential motion. Excessive smoothing blunts the upper strain tail and fitting independent noisy tracks inflates spatial derivatives.

## Regimes

Each regime has ten independent draws. Every draw has 273 material vertices, 480 triangles, 16 landmark observations, 1,092 unordered candidate points and up to 1,950 independently sampled segmentation points. The cases combine annular contraction or dilation, changes of concavity, commissural shear, local tissue excursions, an anisotropic correlation peak, persistent sector ghosts, missing tracks, occlusion and clutter. The verifier shuffles cases within each suite. Values below are generator parameters, with signs preserved. Loss is outside the local dropout patch. Width, billow and twist are in mm. Focal scale and shadow radius are in material chart units.
''']
from ast import parse,literal_eval
p=Path('../../tasks',s['task_id'])
rows=literal_eval(next(a for a in parse((p/'tests/phantom.py').read_text()).body if type(a).__name__=='Assign').value)
table(t,['Regime','Width','Contraction','Billow','Twist','Focal scale','Loss','Shadow','Clutter'],[[i+1,*r[:5],round(r[5]+.175,3),*r[6:]] for i,r in enumerate(rows)])
t.append('''## Inference and calibration

The oracle uses separate spatial covariance models for tangential motion and height. It resolves the sign and size of a coherent echo shift from measurement uncertainties and landmarks. Exclusive direct/secondary assignments include a missing-primary state. Repeated regularized solves combine soft correspondence precision, anchors and local robust quadratic surface constraints. The pressure to localize accurately competes with the need for spatially smooth derivatives.

During prototyping the candidate shuffle was corrected to permute whole 3D points. No scores from component-wise shuffling are used here. The reference code was then fixed before independent testing. Seed 9315743 prompted adjustments to guardrails for worst-group strain and seed 2460931 prompted adjustments to high-tension and projected-area limits. Both passed before those adjustments. The holdout was generated only after the final contract freeze. All three reported suites use the same generator, case count, code and published gates. Only the RNG seed changes.

Headroom is 100 × (1 − measured / ceiling). Worst means the maximum of the twelve group averages. Compression is 1 minus the smallest signed projected ratio. Upper ratio is the largest such ratio. The first five rows are the binding pooled targets.
''')
suites=[('Dev',67091,'oracle-dev-final','oracle-dev-confirm'),('Stress',2460931,'oracle-stress-lock1','oracle-stress-lock2'),('Holdout',71824063,'oracle-holdout-lock1','oracle-holdout-lock2')]
title=['Motion mm','Normal mm','Area','Principal','Hot']
data=[]
timing=[]
for name,seed,a,b in suites:
    assert ident(a+'/results.json')==ident(b+'/results.json')
    data.append(row(a))
    for d in [a,b]:
        sec,mb=time_rss(d)
        assert sec<=120 and mb<3072
        timing.append([name,seed,d,'1.0',f'{sec:.2f}',f'{mb:.1f}',f'{600/sec:.1f}×'])
metrics=[]
for i,(axis,cut) in enumerate(zip(['Pooled '+z for z in title]+['Worst '+z for z in title]+['Initial mm','Compression','Upper ratio'],limits+caps+[.112,.50,1.8])):
    r=[axis,cut]
    for x in data:
        r.extend([f'{x[i]:.7f}',f'{100*(1-x[i]/cut):.2f}%'])
    metrics.append(r)
table(t,['Axis','Ceiling','Dev','Margin','Stress','Margin','Holdout','Margin'],metrics)
t.append('''Each run passed 120/120 case checks, 60/60 regime error limits and 5/5 pooled limits. Every returned field passed shape and finite-range checks. All projected boundaries were simple. Discrete criteria have no fractional slack.

## Mechanical verification

The exact development tag was built from the public environment. The private check script uses automatic removal, two CPUs, the four required two-thread environment settings, a 3 GiB cgroup memory cap and no networking. The isolated numerical worker uses single-threaded BLAS. Each run starts from a fresh image container, applies the solution, runs the interface check and invokes tests/test.sh. Time is measured inside verify.py and includes all cases, excluding interpreter and library startup. RSS is the conservative sum of parent and child maximum resident sizes, not a cgroup peak measurement. Matching results.json files were compared byte-for-byte per seed.
''')
table(t,['Suite','Seed','Private log directory','Reward','Seconds','Peak RSS MiB','600 s ratio'],timing)
for name,_,a,b in suites:
    t.append(f"* {name} results SHA-256 `{ident(a+'/results.json')}`")
t.append('''
## Negative controls

All controls are executable scripts in a-controls. The per-axis counts below ignore independent physical failures. Multi means groups failing two or more published regime ceilings.
''')
wrong=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline','sector_aware']
counts=[]
pools=[]
for name in wrong:
    d=name+'-dev-locked'
    res=read(d)
    assert Path(d,'reward.txt').read_text().strip()=='0.0' and not res['passed']
    fail=[[int(a>b) for a,b in zip(r,caps)] for r in res['regimes']]
    multi=sum(sum(z)>=2 for z in fail)
    counts.append([name,*map(sum,zip(*fail)),multi,sum(not x for x in res['safe'])])
    pools.append([name,*[f'{x:.7f}' for x in res['pooled']],sum(a>b for a,b in zip(res['pooled'],limits)),'0.0'])
    if name=='strong_competent_baseline':
        strong=multi
        assert strong>=4
table(t,['Control',*title,'Missed pooled','Reward'],pools)
table(t,['Group failures',*title,'Multi','Unsafe groups'],counts)
t.append('''* The untouched starter returns MD. The standalone thin-plate fit and nearest-sample correction runs through its own smoke entry point, leaving the submitted module unchanged. Both yield the same scored geometry.
* The decoupled variant fits a regularized multi-scale field from anchors and covariance-aware candidate assignments without coupling the local segmentation to the fit.
* The strong baseline adds outlier-aware annealed soft assignment, separate low-rank deformation priors, anisotropic precision, local robust quadratic patch regression, posterior weighting and joint surface constraints. It resolves the visible surface but cannot disentangle coherent lateral replica offsets from tissue motion. The material and area limits alone reject it in every group.
* The additional sector-aware control explicitly infers the signed secondary offset, alternates direct and secondary assignment with multiscale kernel regression, then applies robust curvature-aware normal correction. Its physical checks pass. It misses the pooled limits even though the echo artifact is modeled.

No frontier agent trial was run. These controls demonstrate numerical discrimination, not a measured model pass probability. The shared base image and read-only prefetched material are retained.
''')
t.append(Path('extra.md').read_text())
Path('A-REPORT.md').write_text('\n'.join(t))
status=dict(status='ready_for_b',task_id=s['task_id'],subdomain=s['subdomain'],stack=s['stack'],gpu_required=False,repo_url=s['repo_url'],commit_sha=s['head_sha'],real_system_mechanisms=['distance-weighted deformable surface correspondence','two-phase material motion inference under ambiguous tracking and segmentation loss','triangular shell Green-Lagrange and areal strain','signed projection and boundary topology checks'],wrong_controls_failed=len(wrong),strong_baseline_failed_regimes=strong)
Path('A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
