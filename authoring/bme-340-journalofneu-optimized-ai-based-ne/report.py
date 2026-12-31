from pathlib import Path
import json

seed=json.loads(Path('seed_spec.json').read_text())
pool=[.034,.126,.180,.097,.146]
worst=[.0415,.141,.201,.114,.167]
axes=['Response','Activation','Structure','Context','Tail activation']
short='HASCT'
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
trials=['final1','final2','holdout1','holdout2']
def read(name):
    d={'groups':[]}
    for line in Path('runs',name+'.log').read_text().splitlines():
        key,*rest=line.split()
        if key=='group':
            assert int(rest[0])==len(d['groups'])
            d['groups'].append(list(map(float,rest[1:])))
        elif key in ['pooled','worst']: d[key]=list(map(float,rest))
        elif key in ['physical','reward','peak','seconds']: d[key]=rest[0]
    if 'pooled' in d:
        assert len(d['groups'])==12
        assert [max(z) for z in zip(*d['groups'])]==d['worst']
        assert all(abs(sum(z)/12-y)<1e-14 for z,y in zip(zip(*d['groups']),d['pooled']))
        accept=(d['physical']=='True' and all(x<=y for x,y in zip(d['pooled'],pool))
                and all(x<=y for x,y in zip(d['worst'],worst)))
        assert accept==(d['reward']=='1.0')
    assert d['reward']==('1.0' if name in trials else '0.0')
    return d
runs={k:read(k) for k in trials+controls}
for suite in ('final','holdout'):
    for key in ('groups','pooled','worst','physical'):
        assert runs[suite+'1'][key]==runs[suite+'2'][key]
    assert len(runs[suite+'1']['groups'])==12
    assert runs[suite+'1']['physical']=='True'

def misses(row,limit):
    return ''.join(k for k,a,b in zip(short,row,limit) if a>b)
def pct(x,y): return 100*(1-x/y)
def row(*fields):
    lines.append('| '+' | '.join(map(str,fields))+' |')
def text(s):
    lines.append("\n"+s.strip()+'\n')
def table(*labels):
    row(*labels)
    row(*(['---']*len(labels)))
lines=[]
text('''# Round 0 engineering report

## Scope and grounding

The independently evaluated core is event-related BOLD estimation followed by structural and contextual neural decoding. The supplied 2024 preprint and the repository's 2025 journal record differ in title and authorship. PROVENANCE.md ties the exact preprint sections to the verified commit and records all adaptations. No natural-image generator, pretrained weights, NSD downloads or GPU are needed. The scores measure propagation of acquisition error through a reduced calibrated decoder, with no claim of clinical validation or reproduction of the journal's image results.

The verifier calls the edited preparation and regression modules on every subject. Stimulus grouping from the original data preparation path directly controls the localizer matrix. Its standardized beta outputs feed the two-layer bidirectional recurrent decoder and the raw per-token linear regressors. The verifier executes checked fixed source in its own process for both clean and recovered inputs. The independent parity check (parity.py, parity.log) found exact CPU equality for recurrent forward propagation with identical weights, localizer normalization and repeated-stimulus averaging. The worker receives observations over a pipe and returns only the response and beta matrices. Neither a sidecar executable nor modified readout weights can substitute for the scored path.

## Phantom and inverse problem

The independent check_phantom.py audit verified frame windows, signed anchor indexing, complete event permutations, parcel and localizer counts, finiteness, true physical bounds and 520 distinct beta targets across both seeds. See phantom-audit.log.

Each verification uses 260 independently drawn subjects, 780 scanner runs, 40 unknown stimuli and 16 calibrated anchors per run, 96 permuted voxels in four parcels and an independent 320-stimulus localizer. The phantom draws early and higher visual preferences from common latent scene drives plus individual voxel variability. It convolves signed activation impulses with run- and parcel-specific vascular responses, then adds polynomial drift, correlated Gaussian noise, physiological mixtures and intermittent motion. Nuisance loadings partly overlap the response subspace. The two feature errors measure structural distortion and centered contextual direction, separately from vascular calibration, activation amplitude and tail loss.

The reference infers shared dimensionality from the localizer, estimates parcel nuisance time courses in the weakly responsive spatial complement and suppresses atypical frames. It fits an initial smooth response on calibration events. Recovery alternates between vascular estimation and a joint repeated-event solve with shared factors and private voxel effects. The latter are eliminated analytically before the cross-parcel solve. This balances response bias against amplified noise, preserves small voxel-specific effects and limits the worst stimulus errors. No case identifiers or hidden ground truth enter the solution.

## Blind check and calibration

Pooled and worst locks both apply. Headroom is 100 × (1 − error / ceiling). Worst means the largest of the 12 subject means for a given axis. Values below are rounded for display only. The first calibration (seed 94627391) passed but its worst response error 0.0371591 left only 10.46% against 0.0415. At a relaxed 0.0438 ceiling the second calibration (500871291) also passed, with 26.0% worst response and 14.8% worst context margins. See pilot-results/. The repeated variability in regime 11 motivated doubling that regime to 40 independent subjects while preserving equal regime weights. The extended runs used 0.0425 for response and 0.114 for context. The development response maximum came down to 0.0318974, giving 24.95% margin, so the published gate restores the original tighter 0.0415. The change affects only the post-run comparison. report.py rechecks every full-precision regime score against the published gate. No reward changes. No pooled ceilings or solver code changed during those checks.

The final development seed is 2718. The independent holdout uses 756291843, first evaluated after the revision. holdout_grade.py differs from tests/grade.py only by that seed. Both pairs agree exactly across all printed regime and aggregate rows. Raw logs are in runs/.
''')
table('Lock','Axis','Limit','Dev','Margin','Blind','Margin')
for key,limit in [('pooled',pool),('worst',worst)]:
    for i,(label,cut) in enumerate(zip(axes,limit)):
        x,f=[runs[k][key][i] for k in ('final1','holdout1')]
        print(key,label,pct(x,cut),pct(f,cut))
        assert all(15<=pct(z,cut)<=24 for z in (x,f))
        row(key,label,cut,f'{x:.7f}',f'{pct(x,cut):.2f}%',f'{f:.7f}',f'{pct(f,cut):.2f}%')
text('''
 
All 260 subjects per run passed the hard bounds on both suites. Zero shape, finiteness, response origin, amplitude, peak or lag violations are allowed. All four reference runs passed the integration gate. Discrete gates have no percentage slack.

## Negative controls

The untouched starter and a functioning standalone fixed-response command line both leave the required preparation entry point unimplemented. The latter also executes its own smoke input before verification. The static control integrates both modules, removes quadratic drift and solves a pooled regularized event design with one fixed impulse kernel. The strong control fits a smooth double-gamma library with continuous regularized coefficients, joint repeat regression, frame reweighting, residual physiological component extraction and localizer-derived spatial covariance shrinkage within each parcel. Its full numerical run exercises the same readouts and metrics. It does not use the joint across-parcel latent inverse.

H, A, S, C and T denote response, activation, structure, context and tail, respectively. A dash denotes no violations. Numeric scores are unavailable when the integration gate fails.
''')
table('Control','Reward','Physical','H','A','S','C','T','Failed pooled','Groups failing ≥2')
for k in controls:
    r=runs[k]
    if 'pooled' not in r:
        row(k,r['reward'],'entry failed',*(['n/a']*7))
    else:
        count=sum(len(misses(x,worst))>=2 for x in r['groups'])
        row(k,r['reward'],r['physical'],*(f'{x:.7f}' for x in r['pooled']),misses(r['pooled'],pool) or '–',count)
strong=runs[controls[-1]]
assert count>=4 and len(misses(strong['pooled'],pool))>=2 and strong['physical']=='True'
lines.append('')
table('Regime (zero based)','Main stress','Strong H','A','S','C','T','Failed regime axes')
for i,(desc,values) in enumerate(zip(['mixed interference','slow vascular peak','rapid short-delay runs','parcel dispersion','gain shifts','dense overlap','strong undershoot and four modes','persistent voxel noise','motion bursts','slow response and private variation','fast peak and four modes','combined overlap and drift'],strong['groups'])):
    row(i,desc,*(f'{x:.6f}' for x in values),misses(values,worst) or '–')
text('''
 
## Execution record

The ARM64 image was built from the authorized base with no installs. run.sh records the exact manual Docker arguments. All trials ran offline with two CPUs, the specified thread variables and a 3 GiB cgroup cap. All four controls and both reference pairs use the 260-subject design. The final rebuild changes only the published response limit in the workspace documentation. The peak covers the whole container, including readouts, measured from memory.peak. Elapsed seconds cover the verifier shell, including startup. No time-based accuracy metric is used.
''')
table('Trial','Reward','Seconds','Peak MiB','600 s / time')
for k,d in runs.items():
    secs=int(d['seconds'])
    assert int(d['peak'])<=3*1024**3
    if k in trials: assert secs<=120
    row(k,d['reward'],secs,round(int(d['peak'])/2**20,1),f'{600/secs:.1f}×')
lines.append('')
text('''Harbor 0.28.0 loaded the task configuration. The acceptance runs are direct Docker verifier runs, without a live frontier-agent attempt. These results demonstrate discrimination against the controls. Success or failure of any specific blind agent remains unmeasured.''')
Path('A-REPORT.md').write_text('\n'.join(lines).replace('\nAll 260','\n\nAll 260').replace('\n## Execution','\n\n## Execution')+'\n')
status=dict(status='ready_for_b',task_id=seed['task_id'],subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['rapid event BOLD deconvolution','run and parcel vascular calibration','repeated stimulus beta recovery','bidirectional recurrent structural readout','dual contextual regression'],wrong_controls_failed=4,strong_baseline_failed_regimes=count)
Path('A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
