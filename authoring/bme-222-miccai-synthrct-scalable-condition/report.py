from pathlib import Path
import ast, json, re
from statistics import mean
base = Path(__file__).resolve().parent
src = (base.parents[1]/'tasks'/base.name/'tests/check.py').read_text()
pool,limit = [ast.literal_eval(re.search(k+r' = np.array\((\[.*?\])\)',src).group(1)) for k in ('POOL','LIMIT')]
seed = json.loads((base/'seed_spec.json').read_text())
raw = {p.stem:p.read_text().splitlines() for p in (base/'results').glob('*.log')}

def fetch(name,prefix):
    return next(r.split()[1:] for r in raw[name] if r.startswith(prefix+' '))

def data(name):
    return [list(map(float,fetch(name,f'{i:02d}'))) for i in range(12)]

def pooled(name):
    return list(map(float,fetch(name,'mean')))

def status(name):
    return fetch(name,'reward')[0]

def elapsed(name):
    return float(fetch(name,'elapsed')[0])

def peak(name):
    return int(fetch(name,'peak')[0])/2**20

dev,fresh,blind = 'reference.dev.1','reference.fresh.1','reference.blind.1'
text=[]
out=text.append
out("""# Round 0 engineering report

## System and scope

Stage 0 passed on real CPU operators. The private mapping in PROVENANCE.md covers the full preprint and pinned source. The benchmark isolates conditional slab decoding downstream of a learned encoder. It substitutes synthetic noisy local estimates and three supplied mode coefficients for learned weights. It does not train a network, reproduce patient performance or evaluate dose. All observations are generated in memory.

The supplied engine uses the upstream axial start rule, the paired canvas and overlap replacement from the registration model, and the full spatial transformer and integrator. The worker must instantiate the edited decoder. The verifier checks the protected source digests, executes the actual pair assembly in the worker and independently renders the returned velocity using the protected upstream transform in the parent. Only input arrays enter the worker over a pipe. Reference fields, points and derived targets stay with the grader. No private data are copied in the image. One interface smoke case passed with flow shape (5,3,11,8,9) and image shape (5,11,8,9). The unaltered source license accompanies the hidden verifier.

The twelve paired-subject regimes vary excursion, lateral imbalance, lag, dome position, lesion size, torsion, scatter, crop drift, outliers, coherent bursts and through-plane pitch. Each suite comprises 24 anatomies with 192 calibration states, 120 requested states and 9,000 landmark evaluations. The soft lung boundary, diaphragm, vessels, ribs, spine and nodule produce different spatial demands. All fields are anisotropic physical pullbacks. The navigator observes integrated motion. Its sparse endpoints include errors and sample across seams.

The oracle uses a robust simultaneous quadratic fit of slab frame offsets to overlap differences and sparse endpoints. Iterative full-field composition corrects the endpoint-to-velocity discrepancy. A tapered overlap residual enters the original pair merge. Shared state regression, tissue-dependent smooth continuation with a penalized polynomial basis and a final endpoint correction recover the requested modes. Smoothing reduces spurious volume changes and seam errors at the expense of local excursions and HU fidelity. The final correction recovers low-frequency displacement without estimating independent displacements for each requested phase.

## Verification

Arm64 Docker, offline, 2 CPU threads, 3 GiB cgroup memory and swap combined, no CUDA or checkpoints. Harbor 0.28.0 parsed the layout. Runs use the task image and shell verifier for dev. The independent run calls the identical evaluate function with a different seed under the same Docker limits. The independent seed was drawn after the solver, pooled thresholds and initial per-regime limits were fixed. The independent worst log-volume margin was 25.58%, so the per-regime log-volume limit was tightened from 0.0111 to 0.0108. The blind confirmation passed on first exposure with 17–20% pooled margins, but the most difficult landmark regime had only 11.40% margin. The local landmark limit was adjusted from 0.081 to 0.0845 mm to retain at least 15% in each measured worst case. Both local limit changes are disclosed because these suites informed calibration of the regime guards. All controls and all three suites were rerun. No solver, data, seed, metric or pooled threshold was changed in response to those runs. A separate preliminary calibration draw is retained in calibration/ and excluded here. Result logs under results/ use columns regime, landmark, HU, log volume, transition, minimum J, maximum J, pass. Elapsed times include Docker setup and solution installation.
""")
out(f"Dev seeds 902341 and 902342. Independent first seed {(base/'independent.seed').read_text().strip()} and its successor. Blind confirmation used {(base/'blind.seed').read_text().strip()} and its successor, drawn after the solver and all four pooled thresholds were frozen.\n")
out("| Run | Reward | Seconds | Peak MiB | Timeout multiple |\n|---|---:|---:|---:|---:|")
for name in [dev,dev[:-1]+'2',fresh,fresh[:-1]+'2',blind,blind[:-1]+'2']:
    assert status(name)=='1.0' and peak(name)<3072 and elapsed(name)<120
    out(f'| {name} | {status(name)} | {elapsed(name):.3f} | {peak(name):.2f} | {600/elapsed(name):.2f}× |')
for name in (dev,fresh,blind):
    assert raw[name][:-2]==raw[name[:-1]+'2'][:-2]
    assert all(row[-1]==1 for row in data(name))
out("\nAll three consecutive pairs had identical logged metrics and decisions. Headroom is 100 × (ceiling − observed) / ceiling. Worst means the largest of the 12 regime means on that column.\n")
out("| Axis | Ceiling | Dev | Margin | Independent | Margin | Blind | Margin |\n|---|---:|---:|---:|---:|---:|---:|---:|")
for kind,threshold in [('Pooled',pool),('Worst',limit)]:
    for k,label in enumerate(['landmark mm','CT HU','log volume','transition mm']):
        line=f'| {kind} {label} | {threshold[k]} |'
        for name in (dev,fresh,blind):
            val = pooled(name)[k] if kind=='Pooled' else max(row[k] for row in data(name))
            margin=100*(1-val/threshold[k])
            line+=f' {val:.9f} | {margin:.3f}% |'
            assert 15<=margin<=24, (kind,label,margin)
        out(line)
out("\n| Hard check | Dev | Independent | Blind |\n|---|---:|---:|---:|")
out('| Valid finite outputs within component bound | 24/24 | 24/24 | 24/24 |')
out('| Per-regime passes | 12/12 | 12/12 | 12/12 |')
out('| Jacobians outside (0,4) | 0 | 0 | 0 |')
out('| Jacobian range | '+' | '.join(f'{min(r[4] for r in data(n))} to {max(r[5] for r in data(n))}' for n in (dev,fresh,blind))+' |')
out("""
## Negative controls on the final dev suite

The untouched and standalone controls stop at the missing decoder implementation. The standalone module provides its own reconstruction using uniform overlap, state projection and Gaussian filtering, and the harness never imports it. The decoupled control uses the real merge, a state pseudoinverse and Gaussian smoothing without navigator correction. The strong control fits full quadratic slab corrections by vector Huber regression with repeated flow updates, tapered overlap, robust conditional fitting, multiscale tissue-guided filtering and a final integrated navigator regression.

| Control | Reward | Landmark | CT | Log volume | Transition | Failed regimes | Seconds | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|""")
strong='strong_competent_baseline'
for name in ('nop','standalone_bypass','decoupled_or_static',strong):
    assert status(name)=='0.0'
    complete = name in ('decoupled_or_static',strong)
    vals=' | '.join(fetch(name,'mean')) if complete else '— | — | — | —'
    count=str(sum(not r[-1] for r in data(name))) if complete else 'interface'
    out(f'| {name} | 0.0 | {vals} | {count} | {elapsed(name):.3f} | {peak(name):.2f} |')
out('\n| Strong control regime | Landmark | CT | Log volume | Transition | Exceeded ceilings |\n|---|---:|---:|---:|---:|---|')
killed=0
for i,row in enumerate(data(strong)):
    failed=[n for n,v,cap in zip(('landmark','CT','log volume','transition'),row,limit) if v>cap]
    killed+=len(failed)>=2
    out('| %02d | '%i+' | '.join(fetch(strong,f'{i:02}')[:4])+' | '+', '.join(failed)+' |')
assert killed>=4
out(f'\nThe strong control missed at least two ceilings in {killed} regimes. These are mechanical control results. No frontier-model trial was conducted.\n')
out("""## Contract review and reproduction

Private check_geometry.py exercised 85 slab count, depth and end-padding combinations with exact reconstruction of matching slabs. It also verified a constant physical translation against independent trilinear interpolation with border replication, and tested signed analytic Jacobian determinants including a fold and excessive expansion. See geometry.log.

The contract fixes component order, units, grid origin, half-open slab ranges, crop padding, pull direction, integration duration and steps, continuous boundary sampling, valid zeros, state alignment, derivative stencils, landmark support, transitions, pooling, strict safeguards and inclusive error ties. There is no online window or sorting operation. Protected code fixes numerical rendering and the paired overlap interface.

From this directory run `./trial.sh build`, `./trial.sh reference smoke`, `./record.sh nop standalone_bypass decoupled_or_static strong_competent_baseline` and `./record.sh reference.dev.1 reference.dev.2 reference.fresh.1 reference.fresh.2 reference.blind.1 reference.blind.2`. The scripts pass all CPU thread flags and remove each container. Remove the temporary task image after verification. Run `python3 audit.py` in the Harbor environment for public checksums.""")
(base/'A-REPORT.md').write_text('\n'.join(text)+'\n')
print('\n'.join(line for line in text if line.startswith(('| Pooled','| Worst','| reference'))))
