import json, hashlib, ast, re
from pathlib import Path
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
seed=json.loads((a/'seed_spec.json').read_text())
for line in (a/'freeze.txt').read_text().splitlines()[:-1]:
    h,file=line.split()
    assert hashlib.sha256((t/file).read_bytes()).hexdigest()==h
data = (t/'tests/verify.py').read_text()
assert (a/'stress/verify.py').read_text()==data.replace('SEED = 719\n','SEED = 2632946740\n')
limits={k:ast.literal_eval(re.search(k.upper()+r' = (\[.*\])',data)[1]) for k in ['pooled','worst']}
axes=['Motion','Supervision','Overlap','Flicker','Tail']
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
runs=['dev1','dev2','stress1','stress2']
results={}
times={}
for name in runs+controls:
    log=(a/'logs'/name).read_text()
    assert 'reward '+('1.0' if name in runs else '0.0') in log
    results[name]=[json.loads(line) for line in log.splitlines() if line.startswith('{')]
    times[name]=tuple(map(int,re.search(r'seconds (\d+) peak (\d+)',log).groups()))
    if name in runs:
        assert len(results[name])==13 and results[name][-1]['passed']
        assert times[name][0]<=120 and times[name][1]<3*2**30
for pair in ['dev','stress']:
    assert results[pair+'1']==results[pair+'2']
strong=results[controls[-1]]
failed=sum(len(v['failed'])>=2 for v in strong[:-1])
assert failed>=4 and sum(v>c for v,c in zip(strong[-1]['pooled'],limits['pooled']))>=2
out=[]
def add(*lines):out.extend(lines)
def row(*cols):add('| '+' | '.join(map(str,cols))+' |')
def header(*cols):row(*cols);row(*(['---']*len(cols)))
add('''# Round 0 engineering report

## Scope and integration

The prefetched paper, code and verified commit are mapped in PROVENANCE.md. No prior B or C report existed. The implementation tests a training subsystem of an ultrasound video segmenter. It does not establish patient performance. It replaces static-image pretraining and the large network with reproducible frozen logit and activation fields and adapts a real 12-channel residual head. The task needs neither clinical images nor weights.

Each suite contains 48 independent scanner calibrations. Each has ten calibration frames and eight different deployment frames at 80 × 96 (864 images per suite). The simulator transports correlated complex scatterers and an irregular capsule through rotation, anisotropic pressure, translation and bending. The measured envelope includes out-of-plane decorrelation, gain modulation, moving shadow, an exterior return and noise. The same scanner response mixes persistent and frame-dependent errors in both sweeps. Deployment changes the gland, motion and speckle realization. Axial and sagittal cross-sections alternate across regimes.

The isolated worker sees only calibration arrays. The two editable entry points are wired through the fixed pipeline. The verifier checks both edits against the starter hashes and pins the remaining Python sources. A separate grader imports the pinned adaptation code. It pulls previous intensities, predictions and local features through the submitted field, evaluates residual-weighted temporal agreement and both foreground and background cosine terms, then backpropagates these together with the restored-view target and teacher losses. This executes the upstream training operators on every accepted submission. The returned weights are the only state passed into deployment. No executable or supplied prediction can replace this held-out forward pass.

The reference uses normalized block matches, robust low-order deformation fitting and symmetric differential refinement. Transported feature changes separate temporally observable drift from persistent bias. A multiscale echo fit distinguishes the inner capsule from the external return. Bidirectional compounding uses composed coordinates to reduce interpolation blur. Sweeps with a stable but displaced contour can score well on flicker, so separate supervision, overlap and tail bounds matter.

## Frozen validation

The development seed was 719. After freezing all task hashes, a fresh 32-bit seed (2632946740) was drawn independently for the second suite. Only the seed differs in stress/verify.py. Each suite was run twice with the exact solution script in new offline ARM64 containers. All per-regime metrics, guards and aggregate JSON values are identical between repeats. Raw output is under logs/. The two smoke checks (starter and solution) both returned Interface OK.

Headroom is 100 × (ceiling − error) / ceiling. Worst means the maximum regime mean on that axis. All comparisons precede rounding.
''')
header('Lock','Metric','Ceiling','Dev','Dev margin','Stress','Stress margin')
for lock,cap in limits.items():
    for i,axis in enumerate(axes):
        cols=[]
        for name in ['dev1','stress1']:
            v=results[name][-1][lock][i]
            h=100*(1-v/cap[i])
            assert 15<=h<=24
            cols.extend([f'{v:.8f}',f'{h:.2f}%'])
        row(lock,axis,cap[i],*cols)
add('','The following are per-case pass/fail safeguards, separate from the ten quantitative locks. The table shows extrema across all frames and pairs. The interface, finite-value checks and source checks passed in every oracle run.','')
header('Suite','Min determinant ≥ 0.55','Max determinant ≤ 1.55','Area deviation ≤ 0.10','Frame error ≤ 0.065','Violations')
for name in ['dev1','stress1']:
    guards=list(zip(*(r['guards'] for r in results[name][:-1])))
    vals=[min(guards[0]),*map(max,guards[1:])]
    row(name,*[f'{v:.7f}' for v in vals],0)
add('','## Wrong controls','')
header('Control','Reward','Result','Regimes failing ≥2 axes')
for name in controls:
    r=results[name]
    if not r:row(name,'0.0','Unchanged required source','Rejected before inference')
    else:
        bad=[axis for axis,v,c in zip(axes,r[-1]['pooled'],limits['pooled']) if v>c]
        row(name,'0.0','Pooled failure on '+', '.join(bad),sum(len(v['failed'])>=2 for v in r[:-1]))
add('','The untouched starter is nop. The independent bypass installs a separate dense inverse search and two-view fusion endpoint without modifying the training tree. The static control projects the starter motion onto affine fields and averages view logits independently of motion. The strongest control uses forward and backward dense inverse search at full resolution, cycle weighting, robust quadratic fitting, transported latent ridge regression with repeated reweighting, multiscale continuous echo optimization and two-way residual-weighted fusion. It clears some regimes and can produce a temporally stable boundary on an adjacent reflector. It fails numerically before any reliance on the safety checks.','')
header('Strong control',*axes,'Failed ceilings','Safe')
for r in strong[:-1]:
    row(r['regime'],*[f'{v:.7f}' for v in r['metrics']],', '.join(axes[i] for i in r['failed']) or 'none',r['safe'])
for name in controls[2:]:
    r=results[name][-1]
    row(name+' pooled',*[f'{v:.7f}' for v in r['pooled']],'see above',r['safe'])
add('','## Reproduction and resource checks','',
    'Harbor 0.28.0 loaded and validated the directory (logs/harbor). Direct Docker trials used the designated image bmebench-a-'+a.name+':dev built from environment/ (build.log). trial.sh uses docker run --rm, two CPUs, a 3 GiB memory limit and no network or GPU request. Invoke it with oracle, oracle plus the absolute stress directory as second argument, or a control name. The CPU-only choice avoids a GPU reservation. No GPU memory was used. Times include verifier startup and are reported at shell second resolution. Peak memory is the container cgroup memory.peak in bytes.','')
header('Run','Seconds','Peak bytes','600 s / run')
for name,(sec,peak) in times.items():
    row(name,sec,peak,f'{600/max(1,sec):.2f}×')
add('','## Contract and handoff audit','',
    'The public contract fixes the time window, no cross-case state, original and reflected grids, pixel-center units, pull direction and replication, boundary derivatives, threshold ties, quantile index, reductions and binary reward. The single smoke example checks shapes and ranges only. audit.py scans the complete task, parses Python and TOML, checks shell syntax and writes the public digest manifest. No user-visible provenance, private paths, mirror addresses or archive metadata were found. No external model trial was run. The controls establish discrimination against their specific algorithms.')
(a/'A-REPORT.md').write_text('\n'.join(out)+'\n')
status=dict(status='ready_for_b',task_id=a.name,subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['B-mode speckle tracking and deformation estimation','equivariant soft supervision repair','motion-weighted temporal and dual-scale feature losses','teacher-regularized adaptation with single-frame deployment'],wrong_controls_failed=4,strong_baseline_failed_regimes=failed)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
