from check import *
import sys
import subprocess

subprocess.run([sys.executable,str(here/'check.py')],check=True)

def get(key):
    return read(here/key)

def table(head,rows):
    fmt=lambda row: '| '+' | '.join(str(k) for k in row)+' |'
    return '\n'.join([fmt(head),fmt(['---']*len(head))]+list(map(fmt,rows)))+'\n'

def miss(r):
    return sum(any(row[k]>limit for k,limit in limits(r)[1].items()) for row in regimes(r))
def wall(r):
    m=re.search(r'real\s+(\d+)m([.\d]+)s',(here/r/'time.log').read_text())
    return int(m[1])*60+float(m[2])

labels=['dev','repeat','validation','validation_repeat']
controlnames=['r0_winner','winner_budget','strong_competent_baseline','sequential_pca','decoupled_or_static','standalone_bypass','nop','dense']
dev=get('dev')
val=get('validation')
names=list(dev['pooled'])
maximum=max(wall(run) for run in labels)
offset=int((here/'validation_offset').read_text())
out=['''# Role A verification, Round 1

The reference passed all 17 cases twice on each seed set. Across both pooled and worst-regime limits the observed margins ranged from 15.08% to 20.89%. The smallest margin was validation airflow. The runs cover 6,341 development and 6,394 validation airflow comparisons, with no reversals. The exact winner, the rate-compliant winner and the joint baseline each exceeded one or more quality limits in every regime.

## Scope

This revision keeps the signal reconstruction task and the original encoder entry point. The paper and release crosswalk in PROVENANCE.md still applies. I checked the local release at babb9652db490cdc2d6416e9dd84cb752776398b. The syntax trees of both decoder forward methods, both encoder building blocks, the mask routine without its decorator, loss_recon_val and sim_loss agree with the checkout. See round1/ground.py and upstream.log. The installed mask generator is used by smoke. The private generator implements the complementary sampling law with minimum coverage and a skewed switching case. The verifier calls the shared encoder, decodes, masks and fuses on the original 100 Hz clock. It scores the installed channel loss, the bankwise cosine and MSE loss and all 90 within-epoch contrastive hinges. The private parity test ran with the starter in the nop container.

The original paper motivates these signals, masked views and losses. The front end, fixed decoder, transmission constraints and synthetic cohorts are benchmark extensions. No patient data, pretrained weights, diagnostic labels or clinical performance claims are involved. The verifier runs in process and checks frozen files, encoder dispatch and relevant function identities. As in the contract it assumes compliant local code, and is not a security sandbox.

## Structural changes

The old solution could regress each bank against its own monitor, then combine the two recovered traces. Now each bank has two different monitor paths. A third electrical source reaches every active input but is absent from both monitors. The source has a drifting envelope, random short surges and colored power overlapping respiration, cortical rhythms or muscle. Switching changes its signed coupling. It competes with genuine shared EEG and ocular activity. The two noise mechanisms follow different gain laws. No disturbance labels or quiet intervals are supplied.

Each epoch has 12,000 visible decoder positions. The transmitter allows 5,000 nonzero words per epoch and 570 per simultaneous patch pair, shared across both banks. Any invisible coefficients consume capacity too. Masking does not hide rate violations. The scorer records all five losses even for an over-budget answer. The full epoch remains available offline. There is no causal claim.

The three lead-group errors compete for the same capacity. Quiet bank segments can lose cosine agreement when words concentrate on high-power bursts. Cross-patch energy shifts can move triplet hinges even at small waveform error. The strict ordering check rejects a single reversal or tie for an attenuated versus recovered breath. Both score ceilings use raw floating-point values. The resource checks include the harness.

## Private reference

The reference jointly fits the monitored paths and gain using channel-dependent spectral weighting and banded curvature regularization. Cross-spectra of simultaneously acquired leads initialize the ten signed return couplings. Alternating fits separate patch-specific return power from changes in the visible lead set, then refine the common waveform using estimated physiological uncertainty. The next monitored fit sees the updated residual. Whole-epoch filtering and energy normalization precede patch projection. Weighted coefficient selection enforces both payload bounds, reserving additional priority for flow detail. No generator parameters, labels, files or seeds enter the reference.

## Replay and discrimination

The original job retained commands and verifier outputs. The exact installed edits were reconstructed in a-controls/r0_winner from the transcript. The replay instructions are there. The archived tests gave 1.0 with all 17 cases passing, including 7,308 qualifying pairs and no reversals. The replay matched every regime's numerical scores, pooled scores, maxima and pair counts from the job exactly. round1/check.py verifies equality. The archived task is untouched.

Each row below ran through the same final Docker verifier on the default seeds. Quality failures count regimes exceeding at least one continuous limit, independent of rate and airflow. Rate failures count regimes with at least one packet or epoch overrun. The five scores are pooled. All these controls passed the integrity, tensor, replay and memory checks.
''']
out.append(table(['Control','Reward','Quality failures /12','Rate failures /12',*names,'Reversals','Wall s'],
[[k,r['reward'],miss(r),sum(not s['budget_ok'] for s in regimes(r)),*[f'{r["pooled"][m]:.7f}' for m in names],r['total_airflow_reversals'],f'{wall(k):.2f}'] for k in controlnames for r in [get(k)]]))
out.append('''
* r0_winner installs the recovered submission unchanged. winner_budget retains its waveform estimator and transmits the largest feasible coefficients by magnitude. This isolates its signal errors from rate rejection.
* strong_competent_baseline is the first working joint Round 1 pilot. It fits both monitor paths, signed bank scalars and varying contact, estimates ten return loadings from simultaneous cross-spectra, alternates cancellation, denoises and obeys both packet limits. It treats return variance as stationary when pooling across switches. The private source is stationary.inc.
* sequential_pca fits the full two-monitor model, then estimates the common mode locally using the principal direction in each patch's upper band, with frequency-weighted projection and the reference packer.
* decoupled_or_static uses separate spectrally weighted 24-tap fits on each lead with both monitors and the same packer. standalone_bypass runs a standalone least-squares and Wiener filter and writes a real waveform file. The verifier ignores that file. nop retains the starter projection. dense runs the reference before word selection to isolate the physical gate.

## Calibration and unseen validation

The private generator extends the twelve acquisition and clinical profiles of the previous independent verifier. The 96-epoch pilots compared a stationary variance fit, patch variance correction and in-band refinement. The 240-epoch calibration used the development seeds and offsets 4201973 and 9187301. Preliminary logs against provisional limits are not gate trials. The two ceilings were centered near 19.5% margin.

The 240-epoch stress study is preserved under round1/stress240. The original serial oracle earned 1.0 on both development and held-out offset 206022622. Concurrent runs on the shared host increased repeat times to 203.557 and 186.947 seconds. I switched to two CPU workers sharing the container limits. Numerical results matched exactly for both cohorts. Under contention, those large batches still took 200.681 and 183.028 seconds. The recovered winner and its packet-limited variant both missed quality limits in all 12 regimes on that larger study. The unchanged oracle and quality limits were retained for the final 120-epoch workload, 1,440 independently synthesized epochs per run. That change trades some statistical precision for verification speed under load. All controls were rerun at the final size. The private serial ablations use the original estimator saved in a-controls/single.inc. The final workers execute NumPy and SciPy only, in acquisition order on return. VmHWM is the main process peak. Docker limits the entire container to 4 GiB.

The final source manifest is round1/freeze.sha256. After freezing the task, a new seed offset of '''+str(offset)+''' was drawn for all twelve validation regimes. The runner copies the tests and changes only the seed literals, including the probe data. Repeat runs use clean containers. The combined gate compares every regime's numerical scores and counts exactly, excluding timing and memory. Headroom is 100 times one minus score divided by limit, applied separately to pooled scores and the maximum over regimes. Easier individual regimes can have more room under the shared worst-case limit.
''')
out.append(table(['Run','Reward','Cases','Reversals / pairs','Max patch','Max epoch','Peak MiB','Wall s'],
[[k,r['reward'],r['counts']['pass'],f"{r['total_airflow_reversals']} / {r['total_airflow_pairs']}",max(s['max_patch_words'] for s in regimes(r)),max(s['max_epoch_words'] for s in regimes(r)),r['peak_rss_mib'],f'{wall(k):.3f}'] for k in labels for r in [get(k)]]))
out.append(f'Longest reference verifier wall time was {maximum:.3f} s. The inner process deadline allowed {570/maximum:.2f}× that duration and the task deadline allowed {600/maximum:.2f}×.\n')
out.append(table(['Scope','Metric','Limit','Dev','Dev margin','Validation','Validation margin'],
[[scope,k,lim[k],*[x for r in [dev,val] for x in [f'{r[scope][k]:.8f}',f'{100*(1-r[scope][k]/lim[k]):.2f}%']]] for scope,lim in zip(['pooled','max_regime'],limits(dev)) for k in names]))
for label,r in [('Development',dev),('Validation',val)]:
    out.append('### '+label+' regime details\n')
    out.append(table(['Regime',*names,'Pairs'],[[s['regime_id']+' '+s['name'],*[f'{s[k]:.7f}' for k in names],s['airflow_pairs']] for s in regimes(r)]))
out.append('''## Reproduction and handoff

From the task root build the environment with `docker build -t bmebench-a-'''+a.name+''':r1 environment`. From the private authoring directory run `round1/run dev oracle`, `round1/run repeat oracle`, `round1/run validation oracle $(cat round1/validation_offset)` and the same command with validation_repeat. For each control use `round1/run NAME NAME`. The archived test command is `round1/run original r0_winner`. The runner uses disposable, network-disabled ARM64 containers, two CPUs and four numerical thread caps of two. Each run has time.log and verifier/{results.json,reward.txt}. Run `python3 -B round1/check.py` for the combined gate. Remove the task tag after verification. The historical B and C reports concern Round 0. Role B should independently verify Round 1, including the common source, the dual word count and the two quality locks. Public files are covered by PUBLIC-HANDOFF.md. Only the single-epoch interface smoke is public.''')
(a/'A-REPORT.md').write_text('\n'.join(out)+'\n')
status=json.loads((here/'previous/A-STATUS.json').read_text())
status.update(round=1,regimes=12,epochs_per_regime=120,observed_margin_pct=[15.08,20.89], status='ready_for_b',real_system_mechanisms=['Switched complementary PSG acquisition','Two monitor paths per bank with time-varying contact','Unobserved nonstationary common return with signed switch-dependent coupling','Shared peak and sustained telemetry limits','Masked reconstruction, contrast preservation and strict airflow ordering'],wrong_controls_failed=sum(get(k)['reward']==0 for k in controlnames),strong_baseline_failed_regimes=miss(get('strong_competent_baseline')),oracle_rewards={k:get(k)['reward'] for k in labels},control_rewards={k:get(k)['reward'] for k in controlnames},archived_winner_reward=get('original')['reward'],min_runtime_factor=round(570/maximum,2),evidence='round1/check.log')
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
