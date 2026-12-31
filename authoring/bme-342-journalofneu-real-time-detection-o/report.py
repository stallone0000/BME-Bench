from summarize import *
names = ['Calibration edit (ms)', 'Miss fraction','False alarm fraction','Playback edit (ms)','Edge error (ms)']
regimes = ['Mixed recruitment','Weak articulation','Competing limb activity','Contact drift','Electrode pops','Intermittent response','Line harmonic','Telemetry loss','Low contrast with movement','Compound instability','Breathy gaps','Transient-rich activity']
oracle=['dev-1','dev-2','stress-1','stress-2']
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
records={k:load(k) for k in oracle+controls}
def digest(k):
    return next(s.split()[-1] for s in (a/'results'/(k+'.log')).read_text().splitlines() if s.startswith('mask digest'))
for k in oracle:
    p,x,sec,mem,r=records[k]
    assert r=='1.0' and sec<120 and mem<3*1024**3
    assert ((1-p/lim>=.15)&(1-p/lim<=.24)).all()
for k in controls:
    assert records[k][-1]=='0.0'
for i in (0,2):
    one,two=oracle[i:i+2]
    assert digest(one)==digest(two)
    for j in (0,1):
        assert np.array_equal(records[one][j],records[two][j])
assert digest('nop')==digest('standalone_bypass')
strong=records[controls[-1]][1]>cap
multi=int((strong.sum(1)>=2).sum())
assert multi>=4
def show(v):
    return ' | '.join(f'{x:.8f}' for x in v)
report=['''# Role A engineering review

## Decision and scope

CPU-only, offline, ready for independent review. This task tests when to open a speech gate using unlabeled ECoG. The intended use is evaluation on phantoms. There is no inference about clinical safety or real-patient accuracy, and no measured frontier-agent success rate.

Each run generates 72 calibration and playback pairs. Each pair has 72 s of calibration and 128 s of playback at 1 kHz, with 16 simulated contacts. There are 1,296 calibration trials and 2,304 playback trials. Speech has variable anticipatory recruitment in both grids. Latent contact sets, colored background, movement on overlapping and separate contacts, gain and impedance wander, line harmonics, impulse artifacts, and flagged data loss perturb the observations. Trial clocks and the day split are public. The true speech reference is private. The synthetic protocol reduces the anatomical montage and changes trial duration from the paper.

## Execution evidence

The verifier checks SHA-256 of the fixed local package and the noneditable prefix, then stages only those four modules, including the submitted suffix of local/clustering.py. The parent builds the signals and runs the original common average, high-gamma extraction pipeline and normalization. The child receives an unlabeled day via Session.fit and upstream dilated stacking. It returns a mask used in the calibration score, followed by 12,800 synchronous playback decisions. Only one vector and its inhibit flag are sent before the corresponding bit is read. Extra programs have no dispatch point. The worker runs without root privileges inside the default root container. See PROVENANCE.md for source differences.

The reference estimates cross-grid contact links on detrended activity, projects two spatial coordinates, then alternates temporally penalized path estimation with state-conditioned precision and background updates. It transfers contrast estimates from the inferred states to a rolling causal joint detector with a unilateral nuisance alternative, hysteresis and bounded gain adaptation. A hardware inhibit forces closure and suppresses updates through recovery. The strong control instead fits a seeded five-start Gaussian mixture, iteratively re-estimates a shrinkage discriminant and temporal path, then transfers the fitted projection to a drift-compensated moving window with separate opening and closing levels. The static control uses smoothed all-contact power. The bypass installs the strong detector outside the integrated module and confirms it imports. The untouched and bypass output hashes match.

An independent dynamic program agreed on 100 edit-distance checks. Whole-trial versus 10-sample packet extraction gave maximum absolute error zero. Dilation and initial zero padding passed. An injected opening during inhibition and a fixed dilation change each returned 0.0. See results/audit.log and results/interlock.log. Harbor parsed the task configuration locally. Docker checks used the prescribed ARM64 development tag, network disabled, two CPUs, four thread variables set to two, and a 3 GiB memory and swap limit. No Docker Compose override or extra install is needed.

## Calibration and repeatability

Initial runs with three sessions per condition passed, but validation seed 81129473 had only 11.51% pooled miss margin. The final protocol uses six independent pairs per condition to reduce sensitivity to individual implants. Validation and exploratory runs are excluded from the final holdout. The shipped seed is 427591. The independent seed 170920388 changes only the generator seed, retaining all profiles, interlocks, reference and limits. The private run script uses a temporary copy of tests for the independent run.

Headroom is 100 × (limit − measured loss) / limit. Each worst value is the maximum across the twelve separate ratios for that metric. Per-condition caps apply independently. The fresh worst calibration guard has 24.05% margin, slightly above 24%. All five binding pooled margins on both suites are inside 15–24%. Schema and interlock checks have no allowed violations. All four successful executions produced legal bits on every frame with zero prohibited openings.

| Metric | Pooled limit | Dev | Margin | Fresh | Margin | Cap | Dev worst | Margin | Fresh worst | Margin |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|''']
p,x=records['dev-1'][:2]
q,y=records['stress-1'][:2]
for i,n in enumerate(names):
    cells=[n]
    for limits, values in ((lim,[p,q]),(cap,[x.max(0),y.max(0)])):
        cells.append(str(limits[i]))
        for v in values:
            cells+=[f'{v[i]:.8f}', f'{100*(1-v[i]/limits[i]):.2f}%']
    report.append('| '+' | '.join(cells)+' |')
report+=['','The digest covers calibration and playback bytes in order. Times measure the verification loop including synthesis and worker startup. Peak memory uses the container cgroup.','',
'| Run | Reward | Seconds | 600 s / seconds | Peak MiB | SHA-256 of decisions |','|---|---:|---:|---:|---:|---|']
for k in oracle:
    _,_,s,m,r=records[k]
    report.append(f'| {k} | {r} | {s:.3f} | {600/s:.2f}× | {m/2**20:.2f} | {digest(k)} |')
report+=['','## Mechanical controls','','Values below follow contract order. A breach count includes conditions exceeding any cap. The last column requires at least two caps exceeded in the same condition. The logs retain full precision.','',
'| Control | Reward | Cal ms | Miss | False alarm | Live ms | Edge ms | Failed pooled axes | Breaches | Multiple |','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
for k in controls:
    u,v,s,m,r=records[k]
    report.append(f'| {k} | {r} | {show(u)} | {(u>lim).sum()} | {(v>cap).any(1).sum()} | {((v>cap).sum(1)>=2).sum()} |')
report+=['','## Per-condition audit','','The last column lists the strong control’s failed caps. The five numeric columns are the development reference. Raw fresh and control rows are in results/.','',
'| Condition | Cal ms | Miss | False alarm | Live ms | Edge ms | Strong control failures |','|---|---:|---:|---:|---:|---:|---|']
for j,n in enumerate(regimes):
    report.append(f"| {j} {n} | {show(x[j])} | "+', '.join(np.array(names)[strong[j]])+' |')
report+=['','## Reproduction','','Build from the task directory using `docker build -t bmebench-a-'+a.name+':dev environment`. In this authoring directory run `./run oracle`, `./run oracle 170920388`, or `./run CONTROL` for each control name above. Each command uses a fresh disposable container. Remove the development tag after use.']
(a/'A-REPORT.md').write_text('\n'.join(report)+'\n')
spec=json.loads((a/'seed_spec.json').read_text())
status=dict(status='ready_for_b',task_id=a.name,subdomain=spec['subdomain'],stack=spec['stack'],gpu_required=False,repo_url=spec['repo_url'],commit_sha=spec['head_sha'],real_system_mechanisms=['Grid-specific ECoG referencing and causal high-gamma log power','Unlabeled spatial state inference with temporal continuity','Cross-day causal speech gating and telemetry inhibit'],wrong_controls_failed=len(controls),strong_baseline_failed_regimes=multi)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
