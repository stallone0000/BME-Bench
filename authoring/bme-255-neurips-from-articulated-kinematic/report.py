from pathlib import Path
import json, re, ast

a = Path(__file__).resolve().parent
task = a.parents[1]/'tasks'/a.name
seed = json.loads((a/'seed_spec.json').read_text())
code = (task/'tests/verify.py').read_text()
def limits(name):
    return ast.literal_eval(re.search(name+r' = np.array\((.*)\)',code)[1])
pool,worst = limits('POOL'),limits('WORST')
names = ['Part','Depth','Joint','Velocity','Acceleration']
regimes = ['Lateral transport','Axial excursion','Wrist roll','Rapid grasp','Poor localization','Sparse landmarks','False detections','Optical blackout','Encoder drift','Repeated slips','Jaw exchanges','Narrow stereo baseline']
ctrl = ['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
oracle = ['final1','final2','blind1','blind2']
logs = {n:(a/'results'/(n+'.log')).read_text() for n in ctrl+oracle}
def nums(s):
    return list(map(float,re.findall(r'\d+\.\d+',s)))
def values(n):
    lines=logs[n].splitlines()
    return nums(lines[lines.index('mean')+1]),nums(lines[lines.index('max')+1])
def reward(n):
    return re.search(r'^([01]\.0)$',logs[n],re.M)[1]
def timing(n):
    m,s=re.search(r'real\s+(\d+)m([\d.]+)s',logs[n]).groups()
    return 60*int(m)+float(s)
def memory(n):
    return int(re.search(r'^([0-9]{6,})$',logs[n],re.M)[1])/2**20
assert all(reward(n)=='1.0' and timing(n)<=120 and memory(n)<3072 for n in oracle)
assert all(reward(n)=='0.0' for n in ctrl)
for x,y in (oracle[:2],oracle[2:]):
    assert logs[x].split('violations')[0]==logs[y].split('violations')[0]
reference = values(oracle[0]),values(oracle[-1])
def missed(row,bound):
    return [n for n,r,b in zip(names,row,bound) if r>b]
def table(n):
    return [nums(s) for s in logs[n].split('regimes\n')[1].split('mean')[0].splitlines()]
failed = [missed(r,worst) for r in table(ctrl[3])]
assert sum(len(f)>=2 for f in failed)>=4
text = ['''# Role A validation

## Scope and critical path

The task reconstructs a 30 Hz nine-coordinate needle-driver trajectory for control-field replay. The source mapping, commit and paper are in PROVENANCE.md. The fit gate passes for the independently executable action-field pipeline. The full video diffusion stack would not fit. The data are synthetic stereo and telemetry from a rigid four-part instrument with two moving jaws. These are simulation results only.

The upstream motion and line operators in action_utils.py are the actual scorer. An immutable prefix check protects geometry and field generation. The implementation must enter through the tracking extension in that same file. A separate interpreter receives optical and encoder arrays only. The verifier projects returned states, checks all physical bounds, renders predicted and target labels, and paints estimated attributes on target support. The common raster avoids rewarding a missing tip. Five competing errors measure coverage, depth, articulation, velocity and acceleration. Heavy smoothing sacrifices contact transients, localization noise contaminates second differences and telemetry slips can resemble rapid articulation.

Each suite uses 576 independent clips, 43,776 recovered poses and 8,640 evaluated frames. Each regime combines motion and sensor corruption. The table below identifies its main challenge. A 30 Hz motion stencil acts on neighbours one frame away even though rendered evaluation frames are spaced five apart. The contract pins reference frames, latency sign, endpoint handling, line ties, pixel quantization, saturation, aggregation and equality. Only a ten-frame stationary schema check is public.

## Reference and controls

The reference detects coincident encoder steps using leave-one-out residuals and covariance downdates, then estimates latency from robust image-flow agreement. Joint banded nonlinear fitting combines redescending stereo residuals, jaw-label reassignment, slip-dependent increment precision and a fourth-difference penalty. Early pilots smoothed too aggressively. Calibration retained fine motion and explicitly modeled group slips. The independent stress run uses frozen code and thresholds.

The baseline estimates lag across all seven possibilities, reassigns jaw observations and runs twelve full-clip Gauss–Newton iterations using vector Huber weights on optical residuals, componentwise Huber on encoder increments and second-difference smoothing. It solves coupled banded systems over all nine coordinates. The static control instead smooths telemetry with a local cubic filter at nominal alignment. The standalone control installs the complete reference in an external module and passes its own smoke check. Both it and the empty workspace leave the required entry point unimplemented.

## Oracle validation
''']
p=text.append
p(f"Development seed 5631521. Calibration checks with 1651273253 and 1414263697 exposed uneven regime margins. All five pooled checks passed both. The worst joint cap was adjusted from 0.00525 to 0.00537 rad after the second check. A third calibration seed 260454773 yielded 24.84% worst part headroom and the cap was tightened from 0.0181 to 0.01785. The tracker remained fixed for all seeds. Final held-out seed {(a/'stress-seed').read_text().strip()} was drawn after calibration. No per-seed solver changes. Headroom is 100 × (ceiling − error) / ceiling. Worst denotes the maximum regime mean on each axis. Repeated logs match at all eight printed decimals.\n")
p('| Lock | Error | Ceiling | Dev | Margin | Held out | Margin |')
p('|---|---|---:|---:|---:|---:|---:|')
margins=[]
for k,bounds in enumerate([pool,worst]):
    for j,b in enumerate(bounds):
        d,h=[r[k][j] for r in reference]
        dm,hm=100*(1-d/b),100*(1-h/b)
        margins.extend([dm,hm])
        p(f"| {['Pooled','Worst'][k]} | {names[j]} | {b:g} | {d:.8f} | {dm:.2f}% | {h:.8f} | {hm:.2f}% |")
print(min(margins),max(margins))
p('\nAll four runs meet the discrete gates. Every result has the required shape and dtype, all rows are finite and within position, rotation and joint bounds. No averaging applies to these gates.\n')
p('| Run | Reward | Verifier seconds | Peak cgroup MiB | 600 s / elapsed |')
p('|---|---:|---:|---:|---:|')
for n in oracle+ctrl:
    p(f'| {n} | {reward(n)} | {timing(n):.3f} | {memory(n):.2f} | {600/timing(n):.1f}× |')
p('\n## Control discrimination\n')
p('| Control | Part | Depth | Joint | Velocity | Acceleration | Pooled failures | Failed regimes |')
p('|---|---:|---:|---:|---:|---:|---:|---:|')
for n in ctrl[:2]:
    p(f'| {n} | — | — | — | — | — | Entry point | Before scoring |')
for n in ctrl[2:]:
    row=values(n)[0]
    p('| '+n+' | '+' | '.join(f'{x:.8f}' for x in row)+f' | {len(missed(row,pool))}/5 | {sum(bool(missed(r,worst)) for r in table(n))}/12 |')
p('\n| Regime | Strong baseline exceeded |')
p('|---|---|')
for r,f in zip(regimes,failed):
    p(f"| {r} | {', '.join(f)} |")
p('''
## Reproduction

Build environment/ as bmebench-a-'''+a.name+''':dev. From this private directory use `./run.sh oracle`, `./stress.sh` and `./run.sh CONTROL` with the four names above. The stress wrapper changes only the seed in a temporary test directory. Raw rewards, metrics and cgroup peaks are in results/. Timing is diagnostic only. All checks used the authorized ARM64 base offline with two CPUs, four thread settings at two, a 3 GiB limit and zero GPU allocation. Harbor 0.28.0 parsed the task. The runs used Docker directly. No live frontier-agent trial or clinical validation was performed.
''')
assert min(margins)>=15 and max(margins)<=24
(a/'A-REPORT.md').write_text('\n'.join(text))
status = dict(status='ready_for_b',task_id=a.name,subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['Articulated stereo instrument tracking','Clock and calibration recovery under occlusion','Projected velocity and 3D acceleration','Nine-channel part-aware control field rasterization'],wrong_controls_failed=4,strong_baseline_failed_regimes=sum(bool(f) for f in failed))
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
