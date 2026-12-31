from pathlib import Path
import json, ast,re

seed=json.loads(Path('seed_spec.json').read_text())
task=Path('../../tasks')/seed['task_id']
source=(task/'tests/verify.py').read_text()
caps = {key: ast.literal_eval(re.search(name+r' = np.array\((.*)\)',source)[1]) for key,name in [('pooled','POOL'),('worst','WORST')]}
def read(name):
    lines=Path('final',name+'.log').read_text().splitlines()
    rows=[list(map(float,line.split()[2:])) for line in lines if line.startswith('family ')]
    result=dict(reward=float(lines[-2]),memory=int(lines[-1])/2**20,rows=rows)
    if rows:
        assert len(rows)==12
        for key in caps:
            result[key]=list(map(float,next(line for line in lines if line.startswith(key)).split()[1:]))
        result['time']=float(lines[-3].split()[-1])
        result['fail']=[i for i,row in enumerate(rows) if sum(x>y for x,y in zip(row,caps['worst']))>=2]
    return result
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
trials=['dev1','dev2','unseen1','unseen2']
d={k:read(k) for k in trials+controls}
for k in trials:
    assert d[k]['reward']==1 and d[k]['time']<120 and d[k]['memory']<3072
for k in controls:
    assert d[k]['reward']==0
for k in ['dev','unseen']:
    assert d[k+'1']['rows']==d[k+'2']['rows']
baseline=d[controls[-1]]
failed=baseline['fail']
assert len(failed)>=4
assert all(all(baseline['rows'][i][j]>caps['worst'][j] for j in (3,4)) for i in failed)
labels=['Centerline mm','Tip mm','Direction degrees','Radius mm','Minimum mm','Attachment fraction']
s=['''# Round 0 engineering report

## Scope and integration

This is an offline reconstruction problem at the output of the slot prediction heads. See PROVENANCE.md for the exact paper and commit crosswalk. The upstream weights and separate segment network were unavailable. No checkpoint, training run or patient data is required or simulated as a claimed reproduction. The core geometry is a recursively reconstructed tree of 3D generalized cylinders with endpoint residuals and shared junctions. Each query has 32 unordered hypotheses per view. The five projections, point spread matrices, corrupted hypotheses and coarse node identities are new phantom measurements designed to exercise this decoder.

The shared NumPy path in core.py retains the upstream octave features, lookup and tree accumulator. pipeline.py uses fixed 2D lifted coordinate inversion, calls inference.decode_clusters, checks disjoint support, pools measurements, and sends only summaries and metadata into vessel.restore. The upstream DecodedTree frontier expands the returned parents through count_edges, get_node and select_incomplete_node_idx. make_parents_single and make_branches_single derive incidence and validate paths. These outputs determine the measured geometry and attachment error. The single-view routines remain as reference code. The oracle extends the decoder in place and replaces the segment module. The verifier pins both shared files. A separate solver with working numerical code cannot supply a result while the decoder remains untouched.

The reference uses capacity-constrained association with cycle repair, robust iterative reassignment using semantic, projected and profile agreement, common offset estimation and multiview reweighting. The geometric fit combines a smooth displacement basis and a separate short-segment rule. Lumen estimation profiles out smooth background variation under the known blur and searches localized depressions with joint gain correction. No case indices, labels or generator parameters enter through the interface. The task is research-only and has no clinical validation.

## Measurement and reproducibility

The dedicated ARM64 CPU image was built using the exact requested tag and base, with no installations. Harbor 0.28.0 parsed task.toml. No GPU or compose overlay is needed. Each manual invocation used run with networking off, two CPUs, all four thread limits set to two, and a 3 GiB memory and swap limit. The final-check script launches a clean container per trial, applies the requested implementation and runs tests/test.sh. Worker and grader exchange numeric arrays. Truth remains on the grader side. The time is the verifier's measured evaluation interval including phantom generation and worker execution. The peak below is the container cgroup memory.peak, with no GPU allocation.

Each suite contains 12 × 60 cases. Development seed 345. Preliminary stress checks used 90843291 and 19522843. Both passed but some worst-family margins were below target. We adjusted the worst-family limits before running a new independent seed 93318648, retaining all calibration logs under evidence. The oracle and pooled limits stayed fixed across these checks. The new seed changes the anatomy, measurements and corruptions within each family, not the family definitions. Reproduce it with a-controls/unseen.sh. The final directory contains raw per-family values. Both pairs agree exactly on all 72 family metrics, including attachment. This tests the numerical implementation and controls. A blind frontier model trial has not been conducted.

| Trial | Reward | Evaluation s | Peak MiB | Timeout / time |
|---|---:|---:|---:|---:|''']
for k in trials:
    v=d[k]
    s.append(f"| {k} | {v['reward']} | {v['time']:.3f} | {v['memory']:.2f} | {600/v['time']:.1f}× |")
s+=['''
## Dual acceptance limits

Headroom is 100 × (limit − error) / limit. The worst row uses the largest family mean separately on each axis. Attachment is a discrete identity check summarized as an error fraction and excluded from continuous calibration. All structural, interface, coordinate, radius, root and support checks passed every tree in all four reference runs with zero violations allowed.

| Lock | Error | Ceiling | Dev | Room | Independent | Room |
|---|---|---:|---:|---:|---:|---:|''']
for key in caps:
    for j,(label,cap) in enumerate(zip(labels,caps[key])):
        a,b=[d[k][key][j] for k in ['dev1','unseen1']]
        x,y=[100*(1-v/cap) for v in [a,b]]
        if j<5: assert min(x,y)>=15 and max(x,y)<=24,(key,j,x,y)
        s.append(f'| {key} | {label} | {cap} | {a:.8f} | {x:.2f}% | {b:.8f} | {y:.2f}% |')
s+=['''
## Mechanical controls

| Control | Reward | Pooled center | Tip | Angle | Radius | Minimum | Attachment | Families over at least two caps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|''']
for k in controls:
    v=d[k]
    vals=' | '.join(f'{x:.8f}' for x in v['pooled']) if v['rows'] else '— | — | — | — | — | —'
    s.append(f"| {k} | {v['reward']} | {vals} | {len(v['fail']) if v['rows'] else 'Interface failure'} |")
s+=['''
The untouched decoder raises NotImplementedError. The separate solver uses its own lookup and complete reconstruction and returns the correct curve array shape on smoke. The actual verifier still enters the unchanged module and fails. The static control uses topology-aware capacity matching, single-pass grouping, geometric least squares and calibrated log-radius averaging. The strong control shares the reference assignment, cycle handling, camera corrections and robust endpoint solver. It uses a curvature-penalized displacement fit with iteratively reweighted projection residuals and an adaptive second-difference inverse for the blurred log profiles with junction constraints. It matches the oracle tip error. Both pooled radius measures fail, with the same two failures in families '''+', '.join(map(str,failed))+'''. The table below uses zero-based IDs.

| ID | Main interacting stresses | Radius | Minimum | Failed family axes |
|---:|---|---:|---:|---|''']
names=['Moderate taper and mixed caliber','Tortuous branches and tip scatter','Foreshortened bifurcations','Severe profile blur and focal narrowing','Short segments, ghosts and narrowing','Registration drift and high bend scatter','Log noise and wide profile blur','Crowded adjacent short bifurcations','Minority branches and coherent distractors','Tortuosity with blurred focal loss','Projected sibling overlap and false tips','Mixed high motion, profile blur and short branches']
for i,(name,row) in enumerate(zip(names,baseline['rows'])):
    bad=', '.join(label for label,x,y in zip(labels,row,caps['worst']) if x>y)
    s.append(f'| {i} | {name} | {row[3]:.8f} | {row[4]:.8f} | {bad or "None"} |')
Path('A-REPORT.md').write_text('\n'.join(s)+'\n')
status=dict(status='ready_for_b',task_id=seed['task_id'],subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['lifted coordinate inversion and unordered child assignment','recursive binary coronary tree reconstruction','multiview 3D centerline recovery','blur-aware lumen radius estimation'],wrong_controls_failed=4,strong_baseline_failed_regimes=len(failed))
Path('A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
