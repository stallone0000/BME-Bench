from pathlib import Path
import json
import ast
import re
import sys

a = Path(__file__).resolve().parent
t = a.parent.parent/'tasks'/a.name
s = json.loads((a/'seed_spec.json').read_text())
code=(t/'tests/grade.py').read_text()
limits=[ast.literal_eval(re.search(x+r' = np.array\((.*)\)',code)[1]) for x in ['POOLED','WORST']]
names=['Log evidence','Location','Attenuation and windows','Query sensitivity']
protocols=['Contrast-enhanced lung slab', 'Low dose, density drift', 'Thick sections with respiratory displacement', 'High contrast and calcification', 'Unilateral dependent fluid', 'Spinal hardware and bright streaks', 'Off-centre opacities and fluid', 'Reduced aeration with HU drift', 'Contrast abdomen with high-density focus', 'Low-dose abdomen with streaks and drift','Abdominal motion and metal', 'Off-centre moving thoracoabdominal slab']
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
runs=['dev1','dev2','stress3','stress4']


def read(key):
    return (a/'logs'/key).read_text().strip().splitlines()


def axes(key):
    return [[float(x) for x in line.split()[1:]] for line in read(key) if line.startswith(('mean ','max '))]


def rows(key):
    return [[float(x) for x in line.split()[1:5]] for line in read(key) if line[:2].isdigit() and ' over ' in line]


def overs(key):
    return [[i for i in range(4) if row[i]>limits[1][i]] for row in rows(key)]


def num(row):
    return ' | '.join(f'{x:.9f}' for x in row)


assert all(read(key)[-2]=='1.0' for key in runs)
assert all(read(key)[-2]=='0.0' for key in controls)
assert read('dev1')[:14]==read('dev2')[:14] and read('stress3')[:14]==read('stress4')[:14]
for key in runs:
    assert len(rows(key))==12
    assert all(len(v)==0 for v in overs(key))
    for j,vector in enumerate(axes(key)):
        print(key, j, [round(100*(1-x/m),3) for x,m in zip(vector,limits[j])])
if 'check' in sys.argv:
    sys.exit()

metrics=[(i,read(i)[-3].split()[1],int(read(i)[-1])) for i in runs]
assert max(float(x[1]) for x in metrics)<120
assert max(x[2] for x in metrics)<3*1024**3
misses=overs(controls[-1])
nf=sum(len(v)>0 for v in misses)
multi=sum(len(v)>1 for v in misses)
assert multi>=4
assert sum(x>y for x,y in zip(axes(controls[-1])[0],limits[0]))>=2

with (a/'A-REPORT.md').open('w') as out:
    def say(line=''):
        print(line,file=out)
    say('''# Role A engineering report

## Fit and architecture

The experiment targets the intermediate CT tokenizer. The official module runs directly in PyTorch with no downloaded weights. The paper's report decoder, GREEN evaluator, SFT and preference training are outside this reduced task. The synthetic benchmark makes no clinical efficacy claim. See PROVENANCE.md for the section map and commit.

Each case starts with a 3D HU phantom containing a soft-tissue envelope, vertebral structure, vessels, lung or abdominal compartments and focal structures. Voxel coordinates and four CT windows go through patch formation, then the vendored relative spatial and through-slice attention layers. Each slab is paired with 96 embedded questions and per-question scale budgets. Positive and negative question directions probe both ends of spatial and radiodensity contrasts. The generator varies location, scan noise and question directions on different seeds. Each hidden regime is a separate scan. The stress suite uses the same physical regimes with independent realizations.

The solver edits the actual svr and tta modules. A field over all frames goes through the adapted global differentiable selector. Only 24 barycentres carry independent information. The 12 pair and 6 quartet means reuse those same entries, so slot order affects the coarse reads. The positive prior reserves mass for each resolution. The retained cross-attention primitive uses those priors without an extra value projection. Changing a coefficient can improve local attenuation yet shift the spatial centroid, log normalizer and local query response at multiple resolutions.

The scorer validates the fixed prefixes and operators by hash, loads them alone in a separate namespace and runs the submitted extensions in a child interpreter. It reconstructs the memory independently. The readout must match an autograd reference for all outputs and a mixed reverse derivative through the entire pack and read path. Scoring uses independently reconstructed values. The standalone control computes a correct dense readout and verifies its derivative, but it cannot populate the required upstream interfaces.

The reference initializes five density-weighted clusterings, pairs nearby clusters hierarchically, and minimizes a joint mixed-moment objective. Analytic reverse gradients drive conditional support refinement. The working sets admit low-directional-derivative patches and reoptimize nonnegative weights and mass logits together. A final correction rebalances the four errors. The deployed response evaluates the upstream reader and its differentiable centred cross moment. An independent 32-direction audit of the shared objective found maximum scaled gradient discrepancy 1.20e−9 and metric discrepancy 1.12e−16 or less (logs/gradients).

## Frozen acceptance gates

Percent headroom is 100 × (limit − measured error) / limit. The pooled statistic is the mean of scan RMS values and the worst statistic is their maximum. A failure of either lock scores zero. Values below are rounded for display.

| Lock | Axis | Limit | Dev | Margin | Fresh | Margin |
|---|---|---:|---:|---:|---:|---:|''')
    for j,lock in enumerate(['Mean','Maximum']):
        for i,name in enumerate(names):
            lim=limits[j][i]
            line=f'| {lock} | {name} | {lim:.5f} |'
            for key in ('dev1','stress3'):
                val=axes(key)[j][i]
                margin=100*(1-val/lim)
                assert 15<=margin<=24, (lim,val,margin)
                line+=f' {val:.9f} | {margin:.2f}% |'
            say(line)
    say('''
All four reference runs passed all 12 interface checks. These are exact gates with no numerical slack percentage for the discrete dimensions. There are 24 slots, 42 pooled entries, 8 output channels and 4 derivative directions. Every logit is finite and inside its allowed interval. The three forward tensors and five cotangent gradients must match at absolute 2e−9 plus relative 2e−8 per element. No loss of a scan or broken gradient is allowed.

## Controls

| Submission | Score | Pooled misses | Failing scans | Reason |
|---|---:|---:|---:|---|
| nop | 0.0 | n/a | interface | Starter raises at calibration |
| standalone_bypass | 0.0 | n/a | interface | Dense standalone predictions cannot replace either extension |''')
    for key,reason in zip(controls[2:],['Static clustered cells with size priors','Three-start full coupled fit on fixed candidate sets']):
        say(f'| {key} | 0.0 | {sum(x>y for x,y in zip(axes(key)[0],limits[0]))}/4 | {sum(bool(x) for x in overs(key))}/12 | {reason} |')
    say('''
Both numerical controls implement the full differentiable response and pass the mechanical gates. The strong baseline uses salience-weighted k-means++ with 20 Lloyd updates, two levels of distance-based pairing, 72 nearest and 48 global patch candidates per slot, and joint L-BFGS-B over selection logits and all scale priors. Each of three starts receives up to 1440 iterations with exact gradients for all four axes. It keeps the best joint objective. The reference can bring in new support as readout errors evolve.

| Submission and lock | Log evidence | Location | Attenuation and windows | Sensitivity |
|---|---:|---:|---:|---:|''')
    for key in controls[2:]:
        for label,vec in zip(['mean','maximum'],axes(key)):
            say(f'| {key} {label} | {num(vec)} |')
    say(f'''
The strong solver exceeded at least one ceiling on {nf} scans and at least two on {multi}. The table lists its scan RMS values. E, L, A and J refer to the columns in order.

| Scan | E | L | A | J | Misses |
|---|---:|---:|---:|---:|---|
'''.rstrip())
    for i,(values,failed) in enumerate(zip(rows(controls[-1]),misses)):
        say(f'| {i:02d} {protocols[i]} | {num(values)} | {" ".join("ELAJ"[k] for k in failed) or "none"} |')
    say('''
## Reproduction and resources

Build the environment with the exact tag `bmebench-a-bme-198-miccai-2-tokenizer-differentiable:dev`. Run `./verify.sh dev1 dev2 stress3 stress4 nop standalone_bypass decoupled_or_static strong_competent_baseline` from this directory. The private run.sh uses disposable ARM64 containers, two CPUs, all four thread variables set to two, network disabled and 3 GiB RAM with no extra swap. The task declares 4096 MB as specified. An internal BLAS limit of one thread avoids overhead on the tiny optimization matrices. No GPU was requested or used. The driver makes no network calls. The 600 second limit is for the whole verifier. Timing is recorded for engineering validation only.

Dev uses seed 15984. Preliminary seeds 9367251 and 37619541 informed calibration. On 37619541, worst sensitivity had only 13.9% margin at 0.00705. Final limits allow 0.00728 for that maximum and also adjust the pooled and maximum location and maximum attenuation allowances. The final independent seed 56384719 was run after freezing these limits. Both pairs reproduced all twelve scan rows and the full printed pooled and maximum metrics exactly. Times are elapsed seconds inside grade.verify, including child startup. Peak memory comes from the container memory.peak counter.

| Run | Reward | Seconds | Timeout factor | Peak MiB |
|---|---:|---:|---:|---:|''')
    for key,sec,mem in metrics:
        say(f'| {key} | 1.0 | {sec} | {600/float(sec):.1f}× | {mem/2**20:.1f} |')
    say('''
Logs under logs/ contain all measured scan errors. Grading uses unrounded values. PUBLIC-HANDOFF.md freezes the solver tree. Tests and the solution stay outside the image. The control results establish separation from the tested solvers. No blind frontier-model trial was run in Role A.''')
status=dict(status='ready_for_b',task_id=a.name,subdomain=s['subdomain'],stack=s['stack'],gpu_required=False,repo_url=s['repo_url'],commit_sha=s['head_sha'],real_system_mechanisms=['CT window and patch encoding with relative spatial and slice attention','global differentiable selection with shared multi-resolution pooling','question-conditioned cross-attention and mixed sensitivity backpropagation'],wrong_controls_failed=4,strong_baseline_failed_regimes=nf)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
