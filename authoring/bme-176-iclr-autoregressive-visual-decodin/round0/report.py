from pathlib import Path
import json
import statistics
from hashlib import sha256

here=Path(__file__).resolve().parent
seed=json.loads((here/'seed_spec.json').read_text())
task=here.parents[1]/'tasks'/here.name
axes=['Neural','Brier','Log','Contrast','Localized','False']
pool=[.660,.385,.755,.416,.480,.187]
limit=[.705,.459,.893,.438,.509,.204]
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
trials=['reference1','reference2','fresh1','fresh2']
def parse(name):
    logs=(here/'runs'/(name+'.log')).read_text().splitlines()
    stats={s.split()[0]:s.split()[1:] for s in logs if s.startswith(('ns ','peak ','reward ','pool '))}
    rows=[list(map(float,s.split()[1:7])) for s in logs if ' elapsed ' in s and s[0].isdigit()]
    pooled=list(map(float,stats.get('pool',[])[:6]))
    maxima=list(map(max,zip(*rows)))
    assert len(rows)==(0 if name in controls[:2] else 12)
    if rows:
        assert all(abs(statistics.mean(x)-y)<1e-14 for x,y in zip(zip(*rows),pooled))
    assert float(stats['reward'][0])==int(name in trials)
    return dict(seconds=int(stats['ns'][0])/1e9,mem=int(stats['peak'][0])/2**30,
                rows=rows,pool=pooled,max=maxima)
data={n:parse(n) for n in controls+trials}
for a,b in (trials[:2],trials[2:]):
    for key in ('rows','pool','max'): assert data[a][key]==data[b][key]
for n in trials+controls:
    assert data[n]['mem']<3 and data[n]['seconds']<=120
def fails(values,caps):
    return [name for name,v,c in zip(axes,values,caps) if v>c]
strong=data[controls[-1]]
kill=sum(len(fails(row,limit))>=2 for row in strong['rows'])
assert kill>=4 and len(fails(strong['pool'],pool))>=2
report=[]
def line(*s):
    report.extend(s)
line('# Role A verification report','',
     '## Scope and integration','',
     'A repeated-target EEG decoder must associate lost markers, estimate the aligned neural coordinates under that uncertainty, and reconstruct contrast fields at four levels. The benchmark adapts the paper’s conditional decoder to calibrated visual stimuli. It does not require human data or claim natural-image or clinical performance. See PROVENANCE.md for citations, source ranges and differences from training at publication scale.','',
     'Harbor 0.28.0 loaded the task through its Task model and confirmed the timeouts, CPUs and GPU count. Execution was verified directly with Docker. The ARM64 neuro-signal image supplies Python 3, NumPy, SciPy and PyTorch. CPU-only inference fits the stated limits. The GPU flag from the seed was waived using the CPU option in the specification. No network, external model weights, package changes or additional services were used. The dev build used the exact prescribed tag. The runtime command in gate.sh uses Docker --rm, network isolation, two CPUs, no GPU and a 2900 MiB memory and swap limit.','',
     'The phantom uses posterior-to-anterior spatial fields and biphasic early and late potentials. Six overlapping stimuli share each of six epochs. Twelve equipment profiles vary interval, autoregressive background, spatial covariance, gain, ocular and line interference, alpha activity, marker persistence, electrode outages and target scatter. Each suite contains 3,840 independent target groups and 23,040 multichannel EEG epochs. Dev seed 631199 and independent seed 88623571 share equipment profiles. The latter redraws nuisance fields, transitions, labels, targets, distractors and noise. Thresholds were fixed before running it.','',
     'The reference whitens observed leads with the stationary boundary correction, integrates nuisance modes and distractors, and constructs likelihood ratios for the shared neural condition. It integrates all 46,656 event histories with joint Gaussian precision and determinant terms. Marginals and conditional first moments drive the upstream neural projection, cached attention blocks, logit head and cumulative residual quantizer. Eight-dimensional coordinates and a 17-entry scalar codebook allow a small pretrained instrument to exercise the full prediction loop. No test-time learning occurs.','',
     'The verifier stages only the allowed files, checks hashes of frozen code and calibration, and runs submission callbacks in a separate process. The main container stays root. The verifier independently checks every returned level via upstream masked forward and cumulative embedding synthesis. A detached prediction script cannot supply either required method. Each group has six condition-specific trajectories. The public smoke is uncalibrated and checks interface behavior only.','',
     'A private direct sensor-covariance calculation in a-controls/crosscheck.py independently checks the reduced model. Maximum absolute differences were 5.52e−13 for slot marginals and 1.26e−13 for conditional means or less. In a clean calibration check on 96 patterns, contrast RMSE declined through 0.4849, 0.3816, 0.1345 and 0.0260. Permuting the stimulus association raised the final error to 0.8329. See crosscheck.log.','',
     '## Oracle margins','',
     'For each lower-is-better error the margin is 100 × (cap − observed) / cap. Worst denotes the largest value over the twelve regimes on that axis. Both repeated runs gave identical printed values at full precision in every cell.','',
     '|Lock|Axis|Cap|Dev|Margin|Fresh|Margin|','|---|---|---:|---:|---:|---:|---:|')
margins=[]
for lock,caps in [('pool',pool),('max',limit)]:
    for i,(axis,cap) in enumerate(zip(axes,caps)):
        values=[data[k][lock][i] for k in ['reference1','fresh1']]
        vals=''
        for v in values:
            head=100*(1-v/cap)
            margins.append(head)
            assert 15<=head<=24,(axis,head)
            vals+=f'{v:.7f}|{head:.2f}%|'
        line(f'|{lock}|{axis}|{cap:.3f}|'+vals)
line('','All four oracle trials passed all discrete gates. Each trial includes 12/12 valid regimes, 23,040 rendered conditions and 92,160 full-resolution level maps. Schema, finite values, bounds, simplex, frozen-source checks, runtime call checks and masked consistency are hard pass/fail requirements. There is no percentage slack on discrete checks.','',
     '|Run|Reward|Verifier seconds|600 s / elapsed|Peak GiB|','|---|---:|---:|---:|---:|')
for n in trials+controls:
    d=data[n]
    line(f"|{n}|{float(n in trials)}|{d['seconds']:.3f}|{600/d['seconds']:.2f}×|{d['mem']:.3f}|")
line('','Timing brackets tests/test.sh and includes interpreter startup. Peak is the container cgroup memory.peak in bytes converted to GiB. Raw per-run records are in runs/.','',
     '## Discrimination','',
     'The untouched workspace and the independent median matched-filter predictor both leave the mandatory hooks unimplemented. The static control uses the full noise model and frozen renderer, propagating prior slot probabilities without EEG-driven association. The strong control uses the same calibrated Gaussian factors as the reference, 37 initializations per group, 24 structured variational updates with chain forward-backward and full latent covariance, evidence-bound selection and run-zero conditional refits. Both numerical controls have the complete reference renderer. Their failures are quantitative.','',
     '|Control|Reward|Neural|Brier|Log|Contrast|Localized|False|Failed pooled axes|Regimes over ≥2 limits|',
     '|---|---:|---:|---:|---:|---:|---:|---:|---|---:|')
for n in controls:
    d=data[n]
    scores='|'.join(f'{x:.7f}' for x in d['pool']) if d['pool'] else '|'.join(['—']*6)
    violations=', '.join(fails(d['pool'],pool)) if d['pool'] else 'entry point'
    count=str(sum(len(fails(r,limit))>=2 for r in d['rows'])) if d['rows'] else '—'
    line(f'|{n}|0.0|{scores}|{violations}|{count}|')
line('','### Strong control by regime','',
     '|Index|Neural|Brier|Log|Contrast|Localized|False|Misses|','|---|---:|---:|---:|---:|---:|---:|---|')
for i,r in enumerate(strong['rows']):
    line(f'|{i}|'+''.join(f'{x:.6f}|' for x in r)+', '.join(fails(r,limit))+'|')
line('','No frontier agent trial was performed. The wrong controls establish numerical discrimination against these implementations. Independent review remains with Role B.','',
     '## Contract audit','',
     'Checked run order, zero-indexed onset and termination, finite support and simultaneous overlap, stationary prehistory, missing-lead semantics, amplitude units, target scatter, matrix orientation, full-epoch availability, slot conditioning, flattening order, position of the neural start, within-level visibility, interpolation edges, cumulative versus clipped fields, floating tolerances and order of averaging. Slot probabilities and continuous token expectations require no tie resolution. Public hashes and anonymity findings are in PUBLIC-HANDOFF.md.')
(here/'A-REPORT.md').write_text('\n'.join(report)+'\n')
status=dict(status='ready_for_b',task_id=here.name,subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['overlapping visual evoked potential inversion with colored EEG noise and lead loss','joint repeated-target event association and neural conditioning','block-causal multiscale attention and cumulative residual vector quantization'],wrong_controls_failed=4,strong_baseline_failed_regimes=kill)
(here/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
print('Margins',min(margins),max(margins),'strong misses',kill)
