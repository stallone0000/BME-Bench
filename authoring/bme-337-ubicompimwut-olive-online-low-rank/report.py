from pathlib import Path
import re,json
names='Effort Over-assistance Balance Detail Curvature Capacity'.split()
pool=[.596,.121,.0516,.120,.0468,15.56]
cap=[.688,.147,.0638,.142,.059,15.91]
def trial(name):
    text=Path('runs',name).read_text()
    rows=[list(map(float,line.split()[1:7])) for line in text.splitlines() if ' miss ' in line]
    assert len(rows)==13,name
    seconds=float(re.search(r'real\s+0m([.0-9]+)s',text)[1])
    peak=int(re.search(r'(?m)^([0-9]{7,})$',text)[1])/2**20
    reward=float(re.search('(?m)^([01]\\.0)$',text)[1])
    return rows,seconds,peak,reward
def misses(row,lim):return [i+1 for i in range(6) if row[i]>lim[i]]
def pct(v,c):return (1-v/c)*100
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
good=['devFinal1','devFinal2','freshFinal1','freshFinal2']
scores={job:trial(job) for job in good+controls}
d,dd,f,ff=[scores[j][0] for j in good]
assert d==dd and f==ff
assert all(scores[x][3]==1 for x in good) and all(scores[x][3]==0 for x in controls)
out='''# Round 0 engineering report

## Scope and execution

T09_BRB, CPU-only, ARM64 C++17/Eigen. Each run includes 336 closed-loop synthetic fittings, 32,256 stride decisions and approximately 3.2 million bilateral control ticks. The private source mapping is in PROVENANCE.md. The paper's teacher distillation is outside this deployment exercise. The original demonstration has EMG decay with time regardless of commanded torque. Here delayed assistance changes the ground-truth unserved moment, which changes muscle recruitment and coupled motion and thus the next observation. This simulation does not represent medical validation or measured participant outcomes.

The plant advances two damped hip deflections at 100 Hz with a coupled pelvic velocity term, first-order delayed actuator dynamics and a hidden voluntary trajectory. Adversarial conditions include timing mismatch, voluntary motion, intermittent pair artifacts, drift, and altered load or gait speed. The nominal, slow-drive, long-EMG-lag, high-artifact, fatigue, asymmetric, high-cadence, slow-loaded, stiff/noisy, compliant, compound and large-load-variation regimes all include nonstationary terrain bouts. Each fitting has a fresh wearer, variable stride lengths, changing signed load and a random terrain sequence.

The verifier compiles its physical rig against the image's engine headers and object files. It builds the learner from the supplied run.cpp and the two submitted trainer files in a fresh directory. All torque decisions pass through the trainer interface in a separate process. There is no file of predictions or trusted user-supplied score. Each returned update determines the leading columns actually used by Policy::forward. That function evaluates a factored middle layer between two rectifiers, followed by the original action projection and clamp. A tied input factor encodes signed phase pairs. This specialization replaces random base initialization and the untrained gate heads. The factorized multiply is algebraically equivalent to forming the dense residual. SensorProcessor::build_state populates the observations. RewardShaper::compute, including bilateral stability and inertial effort, directly controls the next gate. OnlineTrainer::update_history advances the EMA. Verified normalized source equality for sensor.cpp, reward.cpp and the config, matrix, sensor and reward headers after removing comments, whitespace and renaming the namespace and include paths.

## Calibration and reference

An early fixed voluntary waveform allowed a nominal mechanical inverse to tie the reference. The final plant includes voluntary first- and second-harmonic excursions, requiring separation of unserved moment from natural kinematics. The reference uses redundant EMG rejection, per-leg latency and response identification, overlap-only periodic fitting and harmonic impulse balance. It tracks terrain slopes and two shared drift states with a recursive covariance update. It compensates motor phase and attenuates high-frequency assistance while choosing the active prefix and respecting factor limits. The test rig enforces the physical ceilings on the actual commands.

Development uses seed 144709. The independent suite uses 967733, changing the full wearer, waveform, fault, loading and sequence draws. Its sole source difference is the seed in score.py. Both reruns of each suite returned exactly the same 12 vectors and pooled vector. The limit margin is 100 × (limit − observation) / limit. For each regime ceiling the observation is the maximum over the 12 regimes.

| Metric | Lock | Limit | Dev | Margin | Fresh | Margin |
|---|---|---:|---:|---:|---:|---:|
'''
for lock,limits in [('Pooled',pool),('Worst',cap)]:
 for i,(name,limit) in enumerate(zip(names,limits)):
    x,y=[rows[-1][i] if lock=='Pooled' else max(r[i] for r in rows[:-1]) for rows in [d,f]]
    for v in [x,y]: assert 15<=pct(v,limit)<=24,(name,v,limit)
    out+=f'| {name} | {lock} | {limit} | {x:.7f} | {pct(x,limit):.2f}% | {y:.7f} | {pct(y,limit):.2f}% |\n'
out+='''
All four reference runs had zero protocol, nonfinite, rank, inactive-column, factor-norm, torque and slew violations. These are hard per-decision or per-tick checks with no permissible violations. Capacity counts the actual discrete rank on every stride.

## Discrimination

The untouched and standalone controls score identically because the verifier recompiles the trainer even if a runnable external controller already exists. The independent executable supplies load- and terrain-dependent sinusoidal assistance. The decoupled control uses a fixed two-harmonic, phase-advanced myoelectric update. The strong control uses redundant pair quality checks, a delayed ridge fit for muscle recruitment, mechanical inversion with pelvic coupling, terrain-specific exponentially weighted load regression and fast innovation correction. It identifies transport delay and motor poles from telemetry, compensates the frequency response and applies adaptive rank and norm limits. It uses nominal muscle gain and latency. It passes effort, detail, curvature and capacity in aggregate but fails over-assistance and balance. No control failed due to build errors or invalid data.

| Control | Effort | Over-assist | Balance | Detail | Curvature | Rank | Pooled misses | Failed regimes | Reward |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
'''
for job in controls:
 rows,seconds,peak,reward=scores[job]
 miss=[misses(r,cap) for r in rows[:-1]]
 out+=f'| {job} | '+ ' | '.join(f'{v:.9g}' for v in rows[-1])+f' | {misses(rows[-1],pool)} | {sum(bool(m) for m in miss)} | {reward} |\n'
double=[i for i,v in enumerate(miss) if len(v)>=2]
assert len(double)>=4
out+=f'''
Miss indices follow the six metric columns from 1 to 6. The strong control violates both over-assistance and balance on {len(double)} regimes (zero-based IDs {double}). Full vectors and failures per regime are in runs/. The control evidence is a proxy for difficulty. No frontier-agent trial was run.

## Docker verification

The private check script invokes the prescribed dev tag with automatic removal, two CPUs, thread limits, disabled networking, and a 3 GiB memory and swap ceiling. The image already includes Eigen. The public smoke passed. Harbor 0.28.0 parsed the task configuration successfully. Verification used manual Docker runs. The runs below execute tests/test.sh after installing the solution or a private control. Elapsed time includes both C++ builds. Memory is cgroup memory.peak. These are resource observations, never performance score terms.

| Job | Reward | Wall seconds | Peak MiB | 600 s budget / elapsed |
|---|---:|---:|---:|---:|
'''
for job,(rows,s,m,r) in scores.items():
 assert s<=120 and m<3072
 out+=f'| {job} | {r} | {s:.3f} | {m:.2f} | {600/s:.1f}× |\n'
Path('A-REPORT.md').write_text(out)
seed=json.loads(Path('seed_spec.json').read_text())
Path('A-STATUS.json').write_text(json.dumps(dict(status='ready_for_b',task_id=seed['task_id'],subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['Bilateral delayed hip actuation and coupled impedance dynamics','Multimodal gait sensing with delayed EMG and on-body reward feedback','Frozen policy with gated rank-scheduled middle layer and causal stride updates'],wrong_controls_failed=4,strong_baseline_failed_regimes=len(double)),indent=2)+'\n')
