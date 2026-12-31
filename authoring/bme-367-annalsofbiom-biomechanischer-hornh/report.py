from pathlib import Path
import re,json,ast
base=Path(__file__).resolve().parent
t=base.parents[1]/'tasks'/base.name
src=(t/'tests/verify.py').read_text()
limits=[ast.literal_eval(re.search('^'+k+r' = np.array\((.*)\)',src,re.M)[1]) for k in ('LIMIT','CAP')]
names=['Local','Membrane','Fast','Slow','EHZ','CIT']
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
def get(k):
    text=(base/(k+'.log')).read_text()
    rows=[list(map(float,row.split())) for row in re.findall(r'^\d+ \[([^\]]+)\]',text,re.M)]
    expected='0.0' if k in controls else '1.0'
    assert text.splitlines()[-2]==expected,k
    if k in controls[:2]:
        assert 'untouched indentation module' in text
        mean=worst=None
    else:
        assert len(rows)==12 and all(len(r)==6 for r in rows),k
        mean,worst=[list(map(float,r.split())) for r in re.search(r'mean \[([^\]]+)\] max \[([^\]]+)\]',text).groups()]
    m,s=map(float,re.search(r'real\s+(\d+)m([.\d]+)s',text).groups())
    return (mean,worst,rows),m*60+s,int(text.splitlines()[-1])/2**20,expected
logs={k:get(k) for k in ['dev1','dev2','fresh1','fresh2']+controls}
for suite in ['dev','fresh']:
    assert logs[suite+'1'][0]==logs[suite+'2'][0]
    for z in [0,1]:
        print(suite,z,[round(100*(1-v/c),2) for v,c in zip(logs[suite+'1'][0][z],limits[z])])
report=['''# Round 0 engineering report

## What runs

The task reconstructs two pressure-coupled viscoelastic contributions in corneal replicas. Each of 12 anatomy and acquisition settings has 768 independent replicas, four measured pressure histories of 192 points and a fifth unseen standardized ramp and hold. There are 9,216 recovery problems and 7,077,888 scheduled depth samples per suite, including missing observations. No clinical data, weights or network services are involved. The seed's supplied publication is a methods manual. See PROVENANCE.md for the venue discrepancy, rights notice and limitations.

The immutable Go main constructs a 9 × 20 polar shell with 181 nodes and 340 faces, through-thickness material integration, focal weakening or swelling where configured, and prestress at the imaged geometry. The module extension receives that shell directly. Newton equilibrium with pressure normal to the deformed faces and bending at internal edges determines the field. The probe reads the mean membrane tension over each local patch. This modulates the slow component, while the fast component responds locally. The two contributions share the same depth history.

The six extracted source files passed source_check.py against the pinned tree after specified trimming, comment removal, whitespace normalization and import anonymization. The immutable snapshot digest is checked at verification. Only sim/ni.go and submitted Go or Python siblings in sim are taken from the submission, excluding types.go. The reference solution changes the indentation entry point in that upstream file, equilibrates each pressure once per batch and reuses apexTension and indentVE. The independent verifier runs its own Go shell and contact replay. Hidden depth histories come from a separate vectorized discrete contact implementation. The submitted process sees force, corrupted depth, site and shell data. No score depends on wall-clock speed within the limits.

## Inverse reference

The estimator carries the displacement, both relaxation histories and their log-parameter sensitivities through each force record. Initial short-lag contrasts reduce reset bias. The joint robust updates eliminate a free affine depth calibration and search possible persistent reset times with cumulative weighted projections, while retaining samples after a reset. Each proposed nuisance subspace also projects the sensitivity matrix. Four bounded material estimates are then used for the new pressure's independent standard test. A separate centered finite difference check at three tensions and three material states over 192 steps gave a maximum absolute sensitivity discrepancy of 1.64e-9 µm per log unit or less (derivative.log).

A preliminary 192-replica run tested feasibility. Two 384-replica pilot groups showed variation in the worst creep loss. Both are development data and were combined to stabilize the final comparison. Final development seeds are 693137 and 80734291. The independent stress seeds are 15409723 and 57110467. They refresh locations, latent properties, shifts, bursts, omissions and noise within all twelve regimes. The stress runs only override the seed tuple on a disposable copy. Each run starts from a clean image. The two repeats of each suite agree in every reported regime score and both summary vectors.

## Quantitative gates

Each percentage margin is 100 × (ceiling − observed) / ceiling. The worst column uses the largest mean across the 12 regimes for that axis. CIT uses absolute percentage points. All other axes use 100 times absolute natural log ratio. No clinical interpretation is implied.

| Gate | Axis | Ceiling | Dev | Margin | Fresh | Margin |
|---|---|---:|---:|---:|---:|---:|''']
for i,label in enumerate(['Pooled','Worst']):
    for j,key in enumerate(names):
        bound=limits[i][j]
        x,y=[logs[s][0][i][j] for s in ['dev1','fresh1']]
        report.append(f'| {label} | {key} | {bound} | {x:.6f} | {100*(1-x/bound):.2f}% | {y:.6f} | {100*(1-y/bound):.2f}% |')
report.append('''
All four reference runs returned one complete finite record per replica. Discrete gates allow zero failures. Every estimate was in the specified positive material box, all five tension checks met 1e-9 N/mm and every EHZ and CIT replay met 1e-6 absolute tolerance with EHZ strictly between 0 and 500 kPa and CIT strictly between 0 and 100%. These consistency tolerances are hard invariants.

## Independent controls

The unchanged starter and the separate executable fail the integration check. The latter compiles a complete predictor in an independent tree and leaves the designated module untouched. The static control balances the actual shell and uses fixed material values with the real pressure-dependent forward response. The competing solver uses the same correct sensitivities, three bounded starts, 24 iterations each, joint soft-L1 regression, affine nuisance elimination, local median reset detection at two scales and joint jump-amplitude refitting. It reruns detection after the fit improves and selects by robust loss. Both numerical controls pass the shape and physical replay checks. Their losses determine rejection.

| Control | Reward | Local | Membrane | Fast | Slow | EHZ | CIT | Regimes failing at least two caps |
|---|---:|---:|---:|---:|---:|---:|---:|---:|''')
for k in controls:
    (mean,_,rows),_,_,reward=logs[k]
    fail=sum(sum(x>b for x,b in zip(row,limits[1]))>=2 for row in rows)
    report.append('| '+k+' | '+reward+' | '+(' | '.join(f'{v:.5f}' for v in mean) if mean else '— | — | — | — | — | —')+' | '+(str(fail) if mean else 'integration')+' |')
assert fail>=4
report.append('''
### Per-regime cap violations by the competing solver

| Index | Local | Membrane | Fast | Slow | EHZ | CIT | Failures |
|---|---:|---:|---:|---:|---:|---:|---:|''')
for i,row in enumerate(rows):
    report.append('| '+str(i)+' | '+' | '.join(f'{v:.5f}' for v in row)+' | '+str(sum(v>b for v,b in zip(row,limits[1])))+' |')
report.append('''
## Mechanical evidence

Docker used the prescribed ARM64 development tag with two CPUs, numerical thread caps, no network, no GPU and a 3 GiB memory and swap ceiling. Timings below cover test.sh, including build and replay. Peak is whole-container cgroup memory. Raw records are the named logs. The private run script reproduces the checks after rebuilding the image. Use argument oracle for development, oracle 15409723,57110467 for stress or the control name for a control.

| Run | Reward | Seconds | Peak MiB | Verifier budget / time |
|---|---:|---:|---:|---:|''')
for k,(_,elapsed,mem,reward) in logs.items():
    assert mem<3072
    if k not in controls:assert elapsed<=120
    report.append(f'| {k} | {reward} | {elapsed:.3f} | {mem:.1f} | {600/elapsed:.2f}× |')
report.append('''
The public smoke passed in both starter and solved states. The full suite was exercised with Docker and the task scripts. There was no separate Harbor agent trial. Baseline rejection measures these controls only and does not establish a pass rate for a specific frontier model.''')
(base/'A-REPORT.md').write_text('\n'.join(report)+'\n')
for suite in ['dev','fresh']:
    for z in [0,1]:
        for axis,(value,bound) in enumerate(zip(logs[suite+'1'][0][z],limits[z])):
            assert .15<=1-value/bound<=.24,(suite,z,axis,value,bound)
spec=json.loads((base/'seed_spec.json').read_text())
status=dict(status='ready_for_b',task_id=base.name,subdomain=spec['subdomain'],stack=spec['stack'],
  gpu_required=False,repo_url=spec['repo_url'],commit_sha=spec['head_sha'],
  real_system_mechanisms=['Prestressed anisotropic layered corneal shell with nonlinear pressure equilibrium',
  'Site-dependent membrane tension coupled to dual-relaxation indentation',
  'Multi-pressure inverse identification from drifted, interrupted force and depth records',
  'Unseen-pressure modulus and creep replay'],wrong_controls_failed=len(controls),strong_baseline_failed_regimes=fail)
(base/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
