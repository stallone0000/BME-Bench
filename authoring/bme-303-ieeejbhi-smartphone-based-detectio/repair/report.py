from pathlib import Path
import json, re, hashlib, subprocess
base=Path(__file__).resolve().parent
a=base.parent
task=a.parents[1]/'tasks'/a.name
seed=json.loads((a/'seed_spec.json').read_text())
names=['dev1','dev2','unseen1','unseen2','second1','second2','confirm1','confirm2']
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
def load(name):
    path=base/(name if name=='finalOriginal' else 'cert_'+name)
    v=json.loads((path/'results.json').read_text())
    v['reward']=float((path/'reward.txt').read_text())
    times=(path/'run.log').read_text()
    v['elapsed']=int(re.search('elapsed_ms=(.*)',times)[1])/1000
    v['peak']=int(re.search('peak_bytes=(.*)',times)[1])/2**20
    assert v['counts']['total']==86 and v['peak']<=3072
    assert v['reward']==(name not in controls)
    return v
data={n:load(n) for n in names+controls+['finalOriginal']}
for name in names+controls:
    for m in data[name]['pooled_metrics']:
        for d in [data[name],data['dev1']]:
            assert d['pooled_metrics'][m]['ceiling']==data['dev1']['pooled_metrics'][m]['ceiling']
            for key,val in d['regime_metrics'].items():
                assert val['metrics'][m]['ceiling']==data['dev1']['regime_metrics'][key]['metrics'][m]['ceiling']
for l,r in zip(names[::2],names[1::2]):
    for k in ['pooled_metrics','regime_metrics']:
        assert data[l][k]==data[r][k]
metrics=list(data[names[0]]['pooled_metrics'])
regimes=list(data[names[0]]['regime_metrics'])
labels=['Wheeze','Crackle','Interference','Quiet','Offset','Modulation']
def results(n,m):
    d=data[n]
    p=d['pooled_metrics'][m]
    peak=max((reg['metrics'][m] for reg in d['regime_metrics'].values()),key=lambda q:q['mean'])
    return p,peak
def nfail(n):
    return sum(sum(v['mean']>v['ceiling'] for v in r['metrics'].values())>=2 for r in data[n]['regime_metrics'].values())
def table(cols):
    write('| '+' | '.join(cols)+' |')
    write('|'+'---|'*len(cols))
def row(*items):
    write('| '+' | '.join(map(str,items))+' |')
out=[]
write=out.append
write(f"""# Role A repair report

The original Role B verifier and all eight final oracle runs passed 86/86. Four controls scored zero. The three seed sets beyond development each contribute 192 different clips. Across these sets the most restrictive margin for each of the six metrics falls in the 15%–24% band. This claim concerns the hardest observed measurement per axis across the sets. It does not hold for every metric on every draw. On the independent confirmation draw, quiet fidelity, spectral offset and modulation are in band. Pooled wheeze, crackle and interference have 38.7%, 39.9% and 32.4% headroom. All values, including the wider margins, appear below.

## What runs

The grading path starts with actual signed 48 kHz stereo pressure samples and an independently timed 4 kHz scope recording. It ends with the adapted source feature map. All recordings are synthetic. The 12 physical regimes each have 16 paired clips, including both event types separately and together, plus negative cases. No patients, proprietary weights, training, network, or GPU are involved. This measures a research signal chain and does not establish clinical safety or diagnostic accuracy.

The fixed pipeline dispatches through the two edited upstream classes. Recording.align applies the manuscript alignment through the adapted low-pass and resampling helpers. The recovered phone, recorded contact and scope enter the repeat, fade and Kaldi bank. The verifier independently loads the frozen reference, constructs both event-bearing and event-free targets, and executes the upstream frequency transform on the source with exposure 0.8. Source centering and sample variance, target moments and affine rendering remain in the path. The grader compares the rendered maps and checks the phone row is unchanged. The four integration checks cover reference hashes, fixed workspace files, and executable edits with intact methods and signatures in each class. See PROVENANCE.md for the paper and source crosswalk.

## Repairs

1. The oracle considers all 1,573 subsets of two through five echoes among lags 1–12, always including direct lag zero. It fits regularized normal equations, then compares short-listed models with blockwise gain fluctuations and a model-volume penalty. The acoustic delay convention reaches 3 ms.
2. Near-proportional microphone intervals estimate leakage and the breath spectrum. A symmetric inverse spectral filter with a noise floor, joint raw and whitened support evidence, cubic splines with adaptive curvature-change regularization, and feedback inversion recover the event-bearing breath. The refit corrects for the noncommutation of moving gains with filtering. No fixed AR coefficients, broadband excitation assumption or median excursion clamp remains.
3. A fixed white-noise calibration through the installed feature operator estimates the log-bank response, scatter and median displacement. The solver separates the shared respiratory envelope from a robustly smoothed spectral continuum, screens persistent lines and transient bursts, and includes conditional innovation variance in missing cells. It uses physical frequency ranges, with no fixed phantom roll-off, learned case profile or fixed variance blend.
4. The contract documents timing, latency, windowing, gain, RMS, pre-gating level, excitation limits, motion, stability, contact and sensor budgets, event occupancy and frequency ranges, and determinism tolerance. Band-limited friction and sustained harmonics remain in the tests.

## Independent regression and calibration

The final solver passed the archived original verifier at its original ceilings on the original seed, including all 86 checks. This is a Docker replay of Role B's tests. A fresh Role B review is still required. The original report and status remain historical. Only the two numeric ceiling dictionaries differ between the frozen original and current verifier. The generator, masks, events, worker, measurement code, reference hashes and binary decision are unchanged.

""")
table(['Error','Original pooled result / cap','Original worst result / cap'])
for label,m in zip(labels,metrics):
    row(label,*[f"{v['mean']:.6f} / {v['ceiling']:.4f}" for v in results('finalOriginal',m)])
write("""
All six pooled ceilings were tightened. The crackle regime cap moved from 0.0520 to 0.0580 to allow for short event overlap. Interference moved from 0.0910 to 0.0975 per regime to cover uncertainty when the useful reference bandwidth is narrow. The other four regime ceilings were tightened.

Exploratory measurements used the original suite and additional development draws (30301–30303, see repair/cal5/run.log). The first new master seed 170961150 passed 86/86 but left only 13.8% pooled wheeze and 8.5% pooled interference margin under preliminary limits. It is retained as calibration evidence under repair/preflight. An alternative amplitude-dependent motion penalty increased error on this draw and was discarded. The solver that passed the original B test was retained. The revised table covers sampling variation in event overlap and excitation. Another pilot (2947582401) passed, but its worst interference margin was only 13.5% and pooled event margins were above 30%. An audit also found a repeated numeric replacement in an intermediate verifier table. The ceiling writer now uses positional replacements, and audit.py checks all 12 values against the contract. Pilot results are excluded from final certification.

Two more seeds were drawn together after freezing the solver and pooled limits. Both passed all 86 checks twice. The second had 14.0% worst-regime modulation margin at 0.0590. The only subsequent change was the regime modulation ceiling to 0.0625. The prior limits are in repair/raw, with pre-adjustment runs in `repair/lock_*`. A and B are unseen by the solver, but informed this final guardrail. A third confirmation seed was drawn after the last ceiling adjustment. All three use 192 independent clips each. The verifier code is identical across all final suites. Only the master seed changes. No clips were selected, rejected or reordered based on scores.

## Final oracle margins

The least-room column reports the smallest margin across all three suites for each metric, without averaging away difficult draws. Individual draws can have wider margins, especially on the sparse event masks. Headroom is 100 × (1 − error / ceiling). Pooled means use eligible clips. Worst is the maximum of the 12 regime means for that metric. Both locks apply independently. The tighter lock gives the binding margin of each axis. Percentages below are descriptive and never used for the decision.
""")
write('### Binding margins across the three new seed sets\n')
table(['Error','A','B','Confirmation','Least room'])
for lab,m in zip(labels,metrics):
    rooms=[min(v['headroom_pct'] for v in results(n,m)) for n in ['unseen1','second1','confirm1']]
    row(lab,*[f'{x:.2f}%' for x in rooms+[min(rooms)]])
write('')
for n,lab,path in [('dev1','Development',None),('unseen1','A','stress.seed'),('second1','B','second.seed'),('confirm1','Confirmation','locked/confirmation')]:
    write('### '+lab+', master seed '+((base/path).read_text().strip() if path else '20260303')+'\n')
    table(['Error','Pooled','Cap','Room','Worst','Cap','Room','Binding'])
    for lab,m in zip(labels,metrics):
        vals=results(n,m)
        row(lab,*[s for v in vals for s in (f"{v['mean']:.6f}",f"{v['ceiling']:.4f}",f"{v['headroom_pct']:.2f}%")],
            f"{min(v['headroom_pct'] for v in vals):.2f}%")
    write('')
    table(['Regime']+labels)
    for key,r in data[n]['regime_metrics'].items():
        row(key,*[f"{v['mean']:.6f}" for v in r['metrics'].values()])
    write('')
write("""## Execution and controls

Each run used the authorized ARM64 CPU image and two-CPU Docker limit with a 3 GiB cgroup cap and no network. Each candidate starts in a fresh container. Wall time covers test.sh, including startup. Memory is peak for the whole container. The harness supplies only the two recorded input arrays to the worker. Both starter and solved smoke tests passed. The audit verified the same nine environment hashes under /workspace and /opt/reference before editing. No trials share solver memory. Each pair has identical full-precision pooled and per-regime results, with 192 valid outputs and norm ratios per run, exact repeat matches across fresh workers, and a passing pure-quiet boundary. All eight discrete checks pass in every oracle run.
""")
table(['Run','Checks passed','Reward','Seconds','MiB','Regimes over ≥2 numeric limits'])
for n,d in data.items():
    row(n,f"{d['counts']['pass']}/86",d['reward'],f"{d['elapsed']:.3f}",f"{d['peak']:.1f}",nfail(n))
write('')
table(['Control, pooled']+labels)
for n in controls:
    row(n,*[f"{v['mean']:.6f}" for v in data[n]['pooled_metrics'].values()])
write('')
table(['Strong baseline by regime']+labels)
for key,r in data[controls[-1]]['regime_metrics'].items():
    row(key,*[f"{v['mean']:.6f}" for v in r['metrics'].values()])
write(f"""
The untouched starter and the independent executable both fail the executable-edit checks. The bypass performs its own FIR separation and feature extraction on a private smoke, but the verifier only runs the integrated workspace. The initial strong control failed the isolated quiet probe. Its final version detects near proportionality and retains the observation in the absence of external excitation. The static control uses aligned least squares and unmasked moments. The strong control estimates quiet leakage and whitening, performs overlapping multiscale Hann-weighted robust ridge fitting over all 13 lags, iteratively removes lung leakage, and masks lines and impulses in calibrated feature space. It exceeds at least two numerical limits in {nfail(controls[-1])} regimes. This count ignores integrity, resource and norm failures.

The slowest final repeated verification took {max(data[n]['elapsed'] for n in names):.3f} s. Peak cgroup usage was {max(data[n]['peak'] for n in names):.1f} MiB across the final oracle runs. The configured 600 s timeout gives {600/max(data[n]['elapsed'] for n in names):.2f}× coverage. Exact JSON results, timings, seed, frozen checksums and the original verifier are in repair/. To replay, run repair/lock from this private directory, then ./verify.sh with dev, unseen, second, confirm, original or a control name. Final evidence uses the `cert_` directory prefix, apart from finalOriginal. Rebuilds retain the seeds in repair/locked/seeds and repair/locked/confirmation. PUBLIC-HANDOFF.md covers every public file.
""")
(a/'A-REPORT.md').write_text('\n'.join(out))
