from audit import *
runs=json.loads((base/'verified.json').read_text())
wall=max(runs[n]['wall'] for n in oracle)
peak=max(get(n)['cases'][-1]['metrics']['peak_rss_kib'] for n in oracle)/1024
all_slack=[v for n in oracle for row in runs[n]['headroom_pct'] for v in row]
report=f"""# Round 1 engineering and verification report

**Ready for independent Role B review.** This is a single CPU streaming task in T01_BSP, neuro-signal. The earlier B and C reviews cover the archived predecessor only.

## Scope and source audit

The original five-level 1/3/12/36/90 scalp partition, 200 Hz temporal patches, shared book, center-tap Phi, expansion, summation and regional contrast remain on the evaluation path. I rechecked upstream revision `a7d86eb307b7f8f1df1884a31910b27e68effdfb`, the two file digests in PROVENANCE.md and the byte comparison against the first 119 lines of the cap source. The implementation extends these operators with a synthetic artifact and contact model. There are no patient outcomes, clinical validation claims or pretrained weights.

The archived solver retained the exact 1,875-state pickup/root/zone law and integrated the three lower scales. Both original trajectory patches replayed without conflicts on the identical starter. The complete recovered file and source hashes are in `a-controls/r0_winner/`. The signatures, output shapes, fixed model and cap still match. Its quantitative failure is reproducible without an adapter.

## What changed

Three simultaneous reference traces overlap the desired rhythms. Every contact has three hidden persistent gains with drift and unmarked discontinuities even across gaps. Broadband excitation can disappear almost completely. Contamination also includes sporadic sample impulses, stochastic pickup, time-varying carrier banks, changing transitions, unequal noise and lost zones. The old per-leaf Gaussian likelihood omits a time-correlated nuisance process. A single packet cannot reliably disambiguate a local token change from a contact change.

The private solution uses robust fitting in the joint signal and monitor space. It carries a Gaussian approximation to each contact's gain posterior, mixes continued and reset hypotheses, and integrates gain uncertainty into a dense observation covariance. A spatial pass screens pickup and root hypotheses before the full tree update. Posterior path and pickup moments feed back into the next gain distribution. The screening step is approximate. On the development workload the screened and unscreened versions agreed within 2e-14 on the preliminary aggregate losses. Tiny BLAS calls use a scoped single-thread limit, restoring caller settings on return. All containers received the requested four two-thread environment settings.

The scoring process holds hidden labels. Its separate worker receives one observation per reply, with no future batch. Physical gates use an independent receiver and check simplex mass, pair magnitudes and triangle bounds. Extra probes cover sensitivity, permutations, extremes, cold blackout, prefix invariance, mutation of returned arrays, deterministic repetition and reset against a new process. Memory accounting adds the largest child RSS to parent peak RSS. Independent checks of one-hot synthesis, 625-path conditional power and enumeration of unmeasured zone histories are recorded in `r1/crosscheck.log`.

W and A score the full montage, including the variance of silent zones. L isolates local detail at received electrodes against the full regional mean. I and F split the same probability reports by unexpected and usual parent-child patterns, exposing the cost of smoothing private activity or overcalling it. O tests propagation through zone outages. Each pooled ceiling is strictly below the mean of its four regime ceilings. Failing even one of the 30 limits gives zero reward.

## Calibration and holdout

The exploratory evaluator initially let the packetwise gain model pass. Scoring received contrast separately and conditioning full-outage losses on the known generating history reduced dilution and sampling noise. Development used 440978 and calibration used 541721. All six pilot suites passed, and all were treated as calibration once used to revise a bound or sampling design. Their logs are kept in the corresponding freeze directories under `r1/`.

| Pilot | Seed | Margins outside the design interval | Subsequent change |
|---|---:|---|---|
| First | 29202922 | 13.37%, 24.49% | Rebalanced the limits |
| Second | 75620992 | 24.64%, 25.28% | Tightened the reseating I and combined O limits and recentered drift L |
| Third | 84532199 | Combined W, A and O at 11.70%, 13.92%, 14.28% | Doubled the combined cohort to 24 to stabilize blackout sampling |
| Fourth | 27082945 | Combined O at 12.86%, reseating A at 24.18% | Integrated missing zone histories and the unseen current root for O and revised limits |
| Fifth | 44149917 | Reseating F at 24.001624% | Tightened that ceiling from 0.220 to 0.217 |
| Sixth | 29296997 | Drift L and A at 26.38%, 25.93% | Extended the cohort increase to every regime and rebalanced limits |

I froze the 96-recording task and drew {seed} independently. Only SUITE_SEED changes in a temporary evaluator copy, regenerating all scored recordings. Short functional probes remain identical. No holdout values are used during inference.

## Docker verification

Image `bmebench-a-{task.name}:r1`, linux/arm64, offline with two CPUs and a 3 GiB cgroup cap. The exact launch options and cleanup trap are in `run.sh`. The verifier ran on 96 × 24 packets plus short probes in each complete trial. All oracle runs passed 23/23. Their repeated per-regime and pooled float64 losses matched exactly within each seed. The longest whole test.sh wall time was {wall:.3f} s, giving {600/wall:.2f}× against 600 s. Maximum combined RSS was {peak:.1f} MiB. Headroom is 100 × (1 − loss / ceiling). Across both seeds the complete range was {min(all_slack):.2f}% to {max(all_slack):.2f}%.

| Trial | Reward | Checks passed | Failed regimes | Wall seconds |
|---|---:|---:|---:|---:|
"""
for name,d in runs.items():
 c=d['counts']
 report+=f"| {name} | {d['reward']} | {c['pass']}/{c['total']} | {d['nreg'] if c['total']==23 else 'not reached'} | {d['wall']:.3f} |\n"
report+="""
The R0 winner, robust packetwise baseline, adaptive decoupled filter and standalone adapter all passed the first 12 functional gates. The strong baseline marginalizes three unknown gains under a fresh Gaussian prior, uses robust time-domain fitting, full covariance, exact temporal pickup/root/zone inference and full path amplitudes. The decoupled version tracks gain moments using monitor information outside the bank only. The standalone method uses a robust subspace projection followed by residual quantization and returns valid outputs through the required class. Nop leaves the starter unmodified.

| Pooled trial | W | L | A | I | F | O |
|---|---:|---:|---:|---:|---:|---:|
"""
def values(v):
 return ' | '.join(f'{x:.6f}' for x in v)
for n in oracle[:2]+wrong[:-1]:
 report+=f'| {n} | {values(scores(n)[0])} |\n'
report+="""
### Local contrast by regime

| Regime | Oracle | Packetwise gain model | Decoupled gain tracker | R0 winner | Ceiling |
|---|---:|---:|---:|---:|---:|
"""
for i,label in enumerate(['Drift','Reseating','Impulses','Combined'],1):
 report+='| '+label+' | '+values([scores(n)[i][1] for n in (oracle[0], wrong[1], wrong[2], wrong[0])]+[lim[i][1]])+' |\n'
report+="""
## Dual limits and actual headroom

| Group | Axis | Limit | Development | Headroom | Fresh | Headroom |
|---|---|---:|---:|---:|---:|---:|
"""
a,b=map(scores,oracle[:2])
for i,group in enumerate(['Pooled','Drift','Reseating','Impulses','Combined']):
 for j,axis in enumerate('WLAIFO'):
  report+=f"| {group} | {axis} | {lim[i][j]} | {a[i][j]:.6f} | {headroom(a,lim)[i][j]:.2f}% | {b[i][j]:.6f} | {headroom(b,lim)[i][j]:.2f}% |\n"
report+="""
## Evidence

Use the task environment as the Docker build context and the tag above. In the authoring directory run `./run.sh oracle dev`, then substitute the seed in `r1/validation.seed` for dev. The repeat labels begin with oracle_repeat. Each control uses its directory name and dev. Per-trial evidence lives under `r1/<label>-<seed>/` as run.log, reward.txt and results.json. Run `python3 -B r1/audit.py` with t exported as the absolute task directory to verify the reported checks. The task file hashes are in `r1/frozen.sha256`. The public handoff lists all eight visible files. Only one shape and finiteness smoke sample is visible. The public scan also covered the private solution and evaluator for identifying strings. The holdout is finite and these measurements do not guarantee performance on arbitrary new draws.
"""
Path('A-REPORT.md').write_text(report)
status=json.loads(Path('archived/A-STATUS.json').read_text())
status.update(round=1,status='ready_for_b',real_system_mechanisms=['five-scale causal EEG dequantization','persistent electrode mixing with hidden drift and resets','robust multichannel artifact inference under impulsive contamination','full-cap and local recovery through zone loss'],wrong_controls_failed=5,strong_baseline_failed_regimes=4,oracle_dev=1.0,oracle_fresh=1.0,validation_seed=int(seed),repeat_metrics_identical=True,continuous_limits=30,headroom_pct=[min(all_slack),max(all_slack)],runtime_margin=600/wall,peak_rss_mib=peak,verification='r1/verified.json',r0_winner_reward=0.0)
Path('A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
