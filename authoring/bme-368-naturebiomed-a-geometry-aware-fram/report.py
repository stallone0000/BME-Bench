"""Build the private report from measured runs and refuse a bad handoff."""
from pathlib import Path
import json, re, ast
a=Path(__file__).resolve().parent
t=a.parent.parent/'tasks'/a.name
seed=json.loads((a/'seed_spec.json').read_text())
axes=['Current','Dynamic','Leakage','Scalp','Localization']
limits=[ast.literal_eval(line.split('np.array(')[1][:-1]) for line in (t/'tests/grade.py').read_text().splitlines() if line.startswith(('POOL =','LIMIT ='))]
for vals in limits:
    assert '| '+' | '.join(f'{v:.3f}' for v in vals)+' |' in (t/'environment/CONTRACT.md').read_text()

def data(name):
    return {s[0]:s[1:] for line in (a/(name+'.log')).read_text().splitlines() if (s:=line.split())}
def scores(log):
    return {k:v for k,v in log.items() if k.isnumeric() or k in ('pool','worst')}
def vec(log,k):
    return list(map(float,log[k]))
def failures(log,k):
    return [axis for axis,x,l in zip(axes,vec(log,k),limits[k!='pool']) if x>l]
def measurements(name):
    log=data(name)
    print(name)
    out=[]
    for k,ceil in zip(['pool','worst'],limits):
        print(k,log[k])
        for axis,x,l in zip(axes,vec(log,k),ceil):
            margin=100*(1-x/l)
            out.append(f'| {name[:-1]} | {k} | {axis} | {x:.7f} | {l:.3f} | {margin:.2f}% |')
            print(axis,round(margin,2))
    return out

if __name__=='__main__':
    doc=['''# Round 0 engineering report

## Scope and execution

This CPU task extends the simulated-evoked path in the pinned source. The two surfaces are irregular corrugated ellipsoids, with outward dipoles, cotangent stiffness, uniform lumped area and 72 retained modes on each 96-vertex surface. A 0.30 S/m homogeneous conductor projects signed currents to a perturbed electrode array. The inversion sees a nominal array. The noise stage uses the upstream topographic projection, zero-baseline padding, covariance sampling and total-power scaling. We then add changing correlated background, drift and finite contact transients before average referencing. The result is 320 ms of 500 Hz EEG, half calibration and half response.

Each suite has 112 independent heads in each of 12 regimes. Cases 00–03 span general recruitment, deep onset, bilateral spread and reduced coverage. Cases 04–07 stress low SNR, fast within-patch latency variation in deep sources, focal bilateral responses with registration error and multiple contact faults. Cases 08–11 cover broad responses with position error, noisy bilateral recruitment, inferior onset and concurrent responses with faults. The exact profiles live in tests/phantom.py. They are simulations, with no patient or surgical decisions and no validation claim about clinical accuracy. The model simplifies tissue boundaries and uses synthetic spatial recruitment instead of the paper’s empirical map library.

## Integration and scoring

The agent extends the adapted prepare_sim_data in utils/simulation.py. It cannot hand in a source matrix. A separate worker receives input arrays without labels and returns bounded numerical arrays over a binary pipe. The grader validates dimensions and finiteness and runs the hash-checked upstream make_sigma and process_evoked_sim adaptation on the original lead field. The latter still whitens data and gain, projects the two hemispheres, solves in mode coordinates, restores amplitude and synthesizes both surfaces. Factorization allows a learned spatial prior. The parent computes all losses on the resulting current map. The untouched starter and an external solver with the starter left intact fail a required integration check. The separate worker avoids ordinary in-process state leakage. As with other same-container tasks it is not a security sandbox.

The contract fixes dipole orientation and units, hemisphere and mode alignment, event sample, complete offline window, differences without padding, spatial kernel, quiet-set strict inequality, power normalization, aggregation and inclusive bounds. No peak selection or ambiguous tie resolution is needed. A small independent check in a-controls/audit.py compares the engine with an augmented least-squares solve and tests signs, null predictions, reference projection and modal span. Separate mechanical tests in validation.log rejected nonfinite traces, a truncated time axis and a changed reconstruction engine with 0.0 each. The numerical cross-check follows.

'''+(a/'audit.log').read_text().strip()+'''

## Reference and calibration

The reference uses shrunk baseline covariance, transient detection and alternating repair with multiscale pursuit. Spatial moments initialize a delay fit. A variable projection step jointly adjusts extent and propagation direction while eliminating unknown pulse spectra. The resulting temporal ensemble supplies the modal covariance root. The upstream inverse combines it with the cleaned traces. A pilot exposed a reversed mask in initial smoothing. The correction was calibrated on development cases, and the partial pilot seed was retired before drawing the independent test seed. No fresh labels or generator code enter the reference.

Each lower-is-better margin is 100 × (ceiling − measured) / ceiling. Worst means the largest of the 12 regime means separately for each axis. Pooled means are unweighted over regimes. All means below are displayed at seven decimals. Grading uses unrounded values.

| Suite | Lock | Loss | Measured | Limit | Margin |
|---|---|---|---:|---:|---:|''']
    for kind in ('dev','fresh'):
        doc.extend(measurements(kind+'1'))
        assert scores(data(kind+'1'))==scores(data(kind+'2'))
        for k,ceil in zip(['pool','worst'],limits):
            for x,l in zip(vec(data(kind+'1'),k),ceil):
                assert .15<=1-x/l<=.24,(kind,k,x,l)
    doc.extend(['', '## Reproduction and checks', '',f'Development seed 31824 and independently drawn seed {(a/"unseen.seed").read_text().strip()} use separate random streams per head and regime. Each was run twice in clean containers. All 12 regime-wise vectors and both aggregate rows agree across repetitions at the seven decimals logged. The two seeds sample the same regime definitions with new anatomies, currents, electrode positions and noise.', '', '| Run | Reward | Regimes passed | Cases meeting all hard checks | Verifier s | Timeout factor | Peak MiB |','|---|---:|---:|---:|---:|---:|---:|'])
    for tag in ('dev1','dev2','fresh1','fresh2'):
        log=data(tag)
        elapsed=float(log['elapsed'][0])
        peak=int(log['peak'][0])/2**20
        assert elapsed<=120 and peak<3072 and log['reward']==['1.0']
        assert len(scores(log))==14
        doc.append(f'| {tag} | 1.0 | 12/12 | 1344/1344 | {elapsed:.3f} | {600/elapsed:.2f}× | {peak:.2f} |')
    doc.extend(['','All hard checks have zero violations in every reference run. They cover the module and engine checks, output schema and bounds, finite reconstruction, a 60 nA·m absolute per-entry cap, and the 1.8 projected gain bound. These are binary checks. Timings are measured by the verifier from suite start through worker exit and the memory peak is the Docker cgroup maximum. No CUDA allocations or network access.','',
    '## Negative controls','',
    '| Control | Reward | Pooled losses in contract order | Failed pooled axes | Failed regimes | Regimes failing ≥2 axes |',
    '|---|---:|---|---:|---:|---:|'])
    names=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
    for name in names:
        log=data(name)
        assert log['reward']==['0.0']
        if 'pool' not in log:
            assert name in names[:2] and 'Required preparation module unchanged' in (a/(name+'.log')).read_text()
            doc.append(f'| {name} | 0.0 | Integration check rejected | — | — | — |')
            continue
        bad=[len(failures(log,f'{i:02d}')) for i in range(12)]
        count=sum(x>=2 for x in bad)
        doc.append(f'| {name} | 0.0 | {", ".join(log["pool"])} | {len(failures(log,"pool"))}/5 | {sum(x>0 for x in bad)}/12 | {count}/12 |')
    assert count>=4 and len(failures(log,'pool'))>=2
    doc.extend(['','The untouched module passes the public smoke test. The separate depth-weighted inverse produces a finite current estimate on the smoke inputs but never plugs into the upstream preparation stage. The static implementation uses shrunk calibration covariance, temporal smoothing and stationary spectral attenuation. The strong implementation uses robust transient interpolation, calibration whitening, a four-scale 768-atom surface bank, shared variance estimation on temporal coefficients, evidence-based pruning, and two posterior-guided artifact refits. It uses the same physical decoder as the reference. These are measured numerical controls. No frontier-model trial is claimed.', '', '### Strong baseline breakdown', '', '| Regime | Current | Dynamic | Leakage | Scalp | Localization | Failed ceilings |','|---|---:|---:|---:|---:|---:|---|'])
    for i in range(12):
        k=f'{i:02d}'
        doc.append('| '+k+' | '+' | '.join(log[k])+' | '+(', '.join(failures(log,k)) or 'None')+' |')
    doc.extend(['','### Replay','','From this private directory run `./docker.sh build`, then `./check.sh fresh1 fresh2 dev1 dev2 nop standalone_bypass decoupled_or_static strong_competent_baseline`. The fresh path calls the same grading function with only its seed changed. Development and control runs use tests/test.sh. Each check uses the prescribed development image, offline, with two CPUs, four thread environment variables set to two, and a 3 GiB container limit. Numerical pools are further limited to one thread per process. The actual public Dockerfile installs nothing. The only public test is a shape and finiteness check. The public manifest, private license and exact source mapping accompany this report. Remove the temporary development tag after replay.'])
    (a/'A-REPORT.md').write_text('\n'.join(doc)+'\n')
    status=dict(status='ready_for_b',task_id=seed['task_id'],subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['Bilateral surface spectral EEG inversion','Covariance-aware evoked response recovery with electrode artifacts','Reconstruction of propagating cortical recruitment under registration error'],wrong_controls_failed=4,strong_baseline_failed_regimes=count)
    (a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
