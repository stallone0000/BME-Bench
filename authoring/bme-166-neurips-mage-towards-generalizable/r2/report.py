from verify import *
r,b,z=check()
dev,_,fresh,_=r
lines=[(root/'intro.md').read_text()]
add=lines.append
add("""
The first new draw passed the reward gate but went down to 12.39% on slope for 40,40,44. The second revision raised the high-skew and high-loading allowances, but another draw changed the hardest recording again. Representation headroom for 36,40,32 fell to 13.86% while 32,36,40 was unusually easy. Both calibration failures and their full receipts remain in `r2/calibration-1` and `r2/calibration-2`.

The final limits treat the four recordings symmetrically. Each axis has one common worst-recording ceiling, a stricter pooled cap and a maximum four-epoch ratio. This protects against difficulty moving between width settings when coordinate selection and contact history change. The verifier enforces the recording maximum by testing all four means individually. Their raw margins appear below, including less demanding recordings. The aggregate margin range in the status file uses all five column maxima, all five pooled values and all five maximum period ratios. The status file also records the range over all individual comparisons.

The final independent draw uses the same full workload with five new seeds generated after hashing the task. There is no per-seed mask or permutation selection. No recordings were dropped. The measured margins apply to the tested suites and are not a guarantee over every possible random draw.

The final limits were also applied to every earlier calibration draw using the raw scores. In the first failed calibration the lowest margin becomes 16.39%. In the second it becomes 20.53%. See `r2/rescore.log` for all rows. The first development suite includes 36 new coordinate arrays per recording and high-precision packet means of 6.469, 6.434, 6.587 and 6.664 millionths in width-table order. The final held-out suite has 6.428, 6.653, 6.321 and 6.509 respectively. These are empirical draws from a common uniform law.

## Measured errors and headroom

On development data the worst four-epoch period set the smallest margin on each of the five metrics (16.31% to 18.30%). On fresh data the pooled limits set it (18.07% to 18.98%). All five pooled and all five worst-recording margins are inside 15% to 24% on both suites. The extra fresh period guards are looser at 26.55% to 27.81%. Some individual recordings have still larger distances to the shared maximum, reaching 29.43% for development slope in 40,40,44. This recording does not determine the maximum. The worst setting for all five metrics changes from 40,32,36 on development to 36,40,32 on the held-out suite.

Each cell shows the measurement followed by 100 × (1 − error / ceiling). Recording and pooled rows are in millionths. Period rows are dimensionless maxima of ratios. The replay column uses the original independent workload with only its 25 caps updated. It did not define period checks.

|Setting|Axis|Ceiling|Dev|Fresh|Blind replay|
|---|---|---:|---:|---:|---:|""")
for name in ['worst_recording',*names[4:],*names[:4]]:
    scale=1 if name=='worst_period' else 1e6
    for m in metrics:
        k=name+'_'+m
        if name=='worst_recording':
            for d in (dev,fresh,b):
                d['byid'][k]=max((d['byid'][n+'_'+m] for n in names[:4]),key=lambda c:c['value'])
        c=dev['byid'][k]
        def cell(d):
            if k not in d['byid']:return '—'
            item=d['byid'][k]
            assert c['ceiling']==item['ceiling']
            return f"{item['value']*scale:.4f} ({margin(item):.2f}%)"
        add(f"|{name}|{m}|{c['ceiling']*scale:g}|{cell(dev)}|{cell(fresh)}|{cell(b)}|")
add("""
## Integrity, reproducibility and resource gates

All 48 waveform hashes and all 30 unrounded scored values repeated within each suite. The two suites shared no waveform hashes. Every fresh-instrument replay matched at both epochs. All graded calls preserved the observed samples exactly, returned finite float32 arrays of shape [1,19,800], preserved inputs and kept the frozen model intact. The integrity checks are pass or fail. Amplitude is capped at 12 and per-lead absolute mean-square deviation at 2e-7. RSS and container peaks are in MiB. Wall seconds include the full test script. The internal runtime check is 560 seconds and the outer timeout is 600 seconds.

|Run|Checks|Reward|Peak amplitude|Power error|RSS|Cgroup peak|Wall seconds|Timeout factor|
|---|---:|---:|---:|---:|---:|---:|---:|---:|""")
for d in r+[b]:
    c=d['byid']
    add(f"|{d['run']}|{d['counts']['pass']}/{d['counts']['total']}|{d['reward']}|{c['graded_amplitude_bound_12']['value']:.4f}|{c['graded_per_lead_unit_power']['value']:.3g}|{d['summary']['peak_rss_mib']}|{d['mib']:.2f}|{d['seconds']:.3f}|{600/d['seconds']:.2f}×|")
add("""
## Wrong controls

Each private control ran through the same test entrypoint. The starter makes no submission. The standalone solver uses spectral interpolation with energy conservation. The static solver fits local timing and loading but omits the persistent common-average template. The Cauchy control adapts the independent robust joint solver with per-word weights. The alternating solver starts jointly and switches to alternating waveform and hardware refinement with additional iterations. The table reports every pass count and the five pooled errors in millionths. A dash means the starter did not produce waveforms.

|Control|Checks|Reward|Voltage|Slope|Rhythm|Peak|Representation|Seconds|
|---|---:|---:|---:|---:|---:|---:|---:|---:|""")
for alias,d in zip(controls,z):
    means=d['summary']['pooled_ppm']
    add(f"|{alias}|{d['counts']['pass']}/45|{d['reward']}|"+'|'.join(str(means.get(m,'—')) for m in metrics)+f"|{d['seconds']:.3f}|")
add("""
Every control returning waveforms exceeded all 30 quality limits. Both strong baselines also exceeded the period caps on all five metrics separately in all twelve periods. The strong alternating baseline passed every integrity and resource check. The joint Cauchy baseline also failed the unit-power check. Their failures stand independently of any additional integrity failures. The two strong solvers' per-recording errors follow in millionths.

|Solver|Widths|Voltage|Slope|Rhythm|Peak|Representation|
|---|---|---:|---:|---:|---:|---:|""")
for alias,d in zip(controls[-2:],z[-2:]):
    for n in names[:4]:
        add(f'|{alias}|{n}|'+ '|'.join(str(d['summary']['regimes_ppm'][n][m]) for m in metrics)+'|')
add("""
## Stress probes

A separate Docker run used the old periodic 2-of-5 pattern, two 10-sample bursts per interval, independent 20-of-50 masks, legal ten-sample boundary crossings and a single lead with coalesced 16-sample bursts followed by seven regular epochs. Only the crossing case represents scored geometry. Each row reports the observed range of epoch voltage MAE, the largest absolute output and maximum per-lead power error. These short regressions check stability and state propagation. Their averages do not replace the recording scores.

|Probe|Epochs|Voltage range in millionths|Peak amplitude|Power error|
|---|---:|---:|---:|---:|""")
tests={}
for line in (root/'adversarial.log').read_text().splitlines():
    kind,i,v,y,power=line.split()
    tests.setdefault(kind,[]).append((float(v),float(y),float(power)))
for name,values in tests.items():
    v,y,p=zip(*values)
    add(f'|{name}|{len(v)}|{min(v):.3f}–{max(v):.3f}|{max(y):.4f}|{max(p):.3g}|')
add("""
## Reproduction

The private `gate` script uses the authorized development tag on the ARM64 CPU base. Docker runs offline as root with two CPU equivalents, the performance-core affinity mask, a 3 GiB container cap and automatic container removal. From this authoring directory use `./gate oracle dev 1` or `./gate oracle fresh 1` after the image build. Controls take their table names as the first argument. Each receipt directory contains gate.log, reward.txt and results.json. The public inventory is in PUBLIC-HANDOFF.md. The full task lock, random seed map, workload, calibration evidence and independent numerical checks are in `r2/`. The blind replay uses `./gate oracle replay 1`. This verification ran the Docker test entrypoint directly. A new native Harbor run and a new blind solver trial are outside these receipts.
""")
summary=dict(status='ready_for_b',task_id=a.name,subdomain='T07_NRE',stack='neuro-signal',gpu_required=False,
    repo_url='https://github.com/kietdoan/mage',commit_sha='7afdd50935b5953bf15ba3af02f1f3988bd86154',
    real_system_mechanisms=json.loads((root/'original/A-STATUS.json').read_text())['real_system_mechanisms'],
    wrong_controls_failed=len(z),strong_baseline_failed_regimes=4,strong_baseline_failed_periods=12,round=2,
    control_rewards={name:d['reward'] for name,d in zip(controls,z)},
    oracle_rewards={s:[v['reward'] for v in pair] for s,pair in zip(['dev','fresh'],[r[:2],r[2:]])},
    independent_workload_replay_reward=b['reward'],deterministic=True,receipts='r2/',
    headroom_pct=[fn(margin(c) for d in r for c in bindings(d)) for fn in (min,max)],
    all_comparisons_headroom_pct=[fn(margin(c) for d in r for c in quality(d)) for fn in (min,max)],
    tightest_per_axis_pct={d['run']:[min(margin(c) for c in bindings(d)[i::5]) for i in range(5)] for d in (dev,fresh)},
    worst_recording_headroom_pct=[fn(margin(c) for d in r for c in bindings(d)[:5]) for fn in (min,max)],
    pooled_headroom_pct=[fn(margin(c) for d in r for c in quality(d)[20:25]) for fn in (min,max)],
    min_runtime_factor=600/max(d['seconds'] for d in r),peak_container_mib=max(d['mib'] for d in r),
    checks_per_suite=45,quality_comparisons=30,binding_limits_per_suite=15,periods=12,
    fresh_seeds=[int(l.split()[1]) for l in (root/'seeds.txt').read_text().splitlines()])
print(summary)
assert summary['headroom_pct'][0]>=15 and summary['headroom_pct'][1]<=28
(a/'A-REPORT.md').write_text('\n'.join(lines))
(a/'A-STATUS.json').write_text(json.dumps(summary,indent=2)+'\n')
