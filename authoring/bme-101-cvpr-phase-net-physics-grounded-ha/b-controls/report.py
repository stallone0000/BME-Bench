from pathlib import Path
import json,datetime
b=Path(__file__).resolve().parent
a=b.parent
task=a.name
root=a.parents[1]
r=[]
def add(x=''):r.append(x)
def load(path):return json.loads(path.read_text())
def row(name,path,duration='—'):
    c=load(path/'results.json')
    reward=(path/'reward.txt').read_text().strip()
    n=c['counts']
    add(f"| {name} | {n['pass']} | {n['fail']} | {n['total']} | {reward} | {duration} |")
    return {(v['family'],v['name']):v for v in c['cases'] if 'value' in v}
add('''# Role B independent verification

**Needs Role A repair.** A classical estimator with a time-weighted frequency fit cleared every check. The frozen suite cannot distinguish it from the oracle at the required binary reward. This finding applies to the independent workloads tested here. It does not establish how the estimator performs on other phantoms.

## Public surface and independence

All eight public hashes matched PUBLIC-HANDOFF.md. No source or local identity leaks were found. The authorized neuro-signal ARM64 base defaults to root. The CPU task uses calibrated regional absorption, spatial softmax, a gated temporal block and signed pulse tracking. I preserved the earlier tests unopened under b-controls/preexisting-tests and wrote the independent suite from the public interface. The frozen.sha256 manifest predates the oracle run. No solution files were consulted for the design.

## Hidden verification

Each of 12 regimes has two independently seeded 840-frame recordings. Diffuse motion, chromatic leakage, moving glints, shadows, high sensor noise, half-grid occlusion, slow and rapid clocks, acceleration, near-resonant interference, long loss and mixed disturbances exercise distinct conditions. Site sensitivities, harmonic morphology, calibration endpoints, moving validity masks and gaps up to 30 frames vary across the suite. The generator produces positive RGB via optical depths and retains the structured interference separately from independent sensor noise.

Two distinct unprivileged Python workers get one copied observation per response. Landlock limits file access and seccomp restricts process and networking operations. The parent validates shapes, real types, finiteness, ranges and the weight cap. Only the two submitted modules are evaluated. The parent checks the public core hash and executes the fixed readout on fresh logits. Malformed candidate responses fail immediately. The contract specifies valid camera frames only.

Each recording contributes one interface check. Five metrics apply to each regime and to the pooled samples. Each mean uses eligible samples at target indices 120–833 with six frames of delay and index 119 for the first slope. All checks including the memory check are mandatory. The supervisor samples process memory every 150 ms using proportional size with RSS fallback, so brief peaks can escape observation. A shell timeout leaves a zero reward on hangs.

## Native Harbor 0.28.0 and offline controls

Both Docker jobs completed with zero Harbor errors. Times below are verifier intervals from trial JSON. The 600 s budget exceeds four times the oracle interval. Raw jobs are under synth/b-verify-jobs with task ID suffixes -oracle and -nop. The remaining rows used b-controls/run.sh in offline Docker. Early exits count only attempted checks, including memory.

| Run | Pass | Fail | Total | Reward | Verify s |
|---|---:|---:|---:|---:|---:|''')
for agent in ['oracle','nop']:
    job=root/'synth/b-verify-jobs'/(task+'-'+agent)
    assert load(job/'result.json')['stats']['n_errored_trials']==0
    trial=next(job.glob('*/result.json'))
    times=load(trial)['verifier']
    dt=lambda key:datetime.datetime.fromisoformat(times[key].replace('Z','+00:00'))
    sec=(dt('finished_at')-dt('started_at')).total_seconds()
    values=row('Harbor '+agent,trial.parent/'verifier',str(sec))
    if agent=='oracle':oracle=values
for label in ['nop','standalone-bypass','static','strong-competent-baseline','short-window']:
    values=row(label,b/label/'logs/verifier')
    if label=='strong-competent-baseline':long=values
short=values
add('''
The untouched starter raises on its first frame. The standalone callable bypass omits the required PyTorch interface. The static control uses uniform weights and fixed outputs. The full classical control fits local leakage coefficients with exponentially weighted regression, balances signed contamination under the weight cap, inverts the gate and fits three harmonics by least squares with bounded frequency search. Its 108-observation frequency fit failed rate in glints, rapid, accel, mixed and pooled scoring.

The short-window variant keeps the same spatial and waveform estimators. It weights frequency residuals with a Gaussian centred 0.48 s before the delayed target, uses a 0.63 s width and a small ridge penalty, and refreshes every second visible clock tick when the frame index is even. It needs no labels, recording IDs or fixture access. Reproduce with bash b-controls/run.sh short-window from this authoring directory.

## Exact measurements

Headroom is 100 × (ceiling − oracle) / ceiling. Memory is in KiB. Other units follow the contract.

| Regime | Metric | Ceiling | Oracle | Headroom | Classical | Time-weighted |
|---|---|---:|---:|---:|---:|---:|''')
defects=[]
for k,v in oracle.items():
    val,limit=v['value'],v['limit']
    margin=100*(1-val/limit)
    assert margin>=15
    add(f"| {k[0]} | {k[1]} | {limit} | {val} | {margin:.2f}% | {long[k]['value']} | {short[k]['value']} |")
    if k[0]=='pooled':
        defects.append(f"{k[1]} {val} / {short[k]['value']} / {limit}")
add('''
## Repair recommendation

Reassess the public dynamics and thresholds against the passing control. Smooth clock changes and slowly varying harmonic structure make local harmonic extrapolation effective across these gaps. Validate stronger within-beat changes, changing harmonic phase and nonstationary optical coupling against both implementations, documenting the supported ranges and retaining at least 15% oracle margin. Keep these results as the frozen comparison.''')
(a/'B-REPORT.md').write_text('\n'.join(r)+'\n')
status={'status':'needs_a_repair','defects':['STRONG_COMPETENT_BASELINE_PASSES: short-window scored 1.0 (90/90), matching Harbor oracle 1.0 (90/90). Pooled oracle / baseline / ceiling, '+', '.join(defects)+'. See B-REPORT.md for every regime.']}
(a/'B-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
