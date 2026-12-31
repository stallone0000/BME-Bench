from pathlib import Path
import re,json
import numpy as np
d=Path(__file__).resolve().parent
task=d.parents[1]/'tasks'/d.name
seed=json.loads((d/'seed_spec.json').read_text())
verify=(task/'tests/verify.py').read_text()
assert verify.replace('BASE = 7719','BASE = 5531580')==(d/'unseen.py').read_text()
limits=[np.array(json.loads(re.search(k+r' = np.array\((.*)\)',verify)[1].replace('[.', '[0.').replace(',.',',0.'))) for k in ('POOLED','WORST')]
oracle=['dev1','dev2','stress1','stress2']
controls=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline','low_attenuation']
runs={}
report=[]
p=report.append
p("""# Role A engineering and validation record

## Scope and execution

The selected paper's subject-disjoint motor imagery arm is a strong fit for a generator-independent experiment. The task exercises the decision to expose a decoder to generated EEG. Each of 12 regimes has eight independently seeded pools with 192 paired scalp recordings each, 18 reference trials, 128 validation and 192 test trials. All partitions are disjoint. The latent bilateral sources, sign, phase, realized covariance change and true hand are known to the simulator. These are phantoms. The benchmark supplies no patient recordings or pretrained generators and makes no clinical efficacy claim.

The solver extends the trimmed runner's cortical signal and teacher stages. The parent verifies the immutable prefix and gate, imports their actual numerical operators, runs the submitted module separately on observations, then recomputes all metrics and decoder decisions. Fixed shrinkage, spectral log and upper triangle are batched versions of the source operators. The upstream agreement and confidence cutoff drives all balanced selections. A shortage prevents deployment and violates the candidate coverage requirement. Test access occurs only after selection. The margin and paired harm checks follow the paper. PROVENANCE.md documents substitutions and the upstream discrepancy on top-up. The MIT notice is preserved separately in UPSTREAM-LICENSE for distribution outside the blind workspace.

The oracle estimates persistent interference directions from pooled spectral residuals, separates channel variance from coherent noise and rechecks local deviations within each rhythm. The resulting frequency-specific spatial inverse preserves source phase. A labeled reference contrast regularized toward contralateral suppression supplies the teacher. Selection on confidence trades coverage against distortion of the most influential samples. Reducing attenuation can preserve log power changes while worsening waveform fidelity. The additional low-attenuation control tests this trade-off.

Private audit.py compares the batched features to the original scalar functions on 208 matrices including zero inputs (maximum absolute difference 0). The original and adapted agreement/quantile filter agreed on 50 random pools before class balancing. Post-cutoff shortage and absent class cases both closed. One public smoke fixture checks only interfaces. The contract fixes the ordering of epochs, channels, bands, sides, participants and time, boundary and FFT conventions, confidence and ratio ties, covariance regularization, arithmetic, all denominators and strict versus inclusive criteria.

## Calibration history

The first independent pool (base 5295025) passed but left only 14.64%, 13.92% and 12.50% headroom for worst-regime covariance, shortlist and tail errors. Their respective maxima were 0.318410, 0.359823 and 0.642247. We raised only those regime ceilings from 0.373, 0.418 and 0.734 to 0.385, 0.429 and 0.766. The archived observations now have 17.30%, 16.13% and 16.16% headroom. The six pooled thresholds, phantom, reference implementation and control algorithms stayed fixed. We retained the first records under calibration/first_limits and ran a new independent seed after freezing the limits.

## Reproduction

Harbor 0.28.0 parsed the manifest with in-container verification and zero GPUs. Run `./run.sh build` then `./run.sh nop standalone_bypass decoupled_or_static strong_competent_baseline low_attenuation dev1 dev2 stress1 stress2`. Each invocation uses an ephemeral ARM64 container, two CPUs, two threads per numerical library, disabled networking and a 3 GiB memory and swap ceiling. Resource figures below are elapsed verifier seconds and container cgroup peak MiB. Full fold records are in the corresponding private logs. The validation used direct Docker runs. No frontier-agent trial was performed.

The fixed suite uses base 7719. After calibration the fresh run used independent base 5531580, changing only the base in unseen.py. Each pool uses the pair (base + 100 × fold index, regime index). Both repeated runs matched exactly on all fold records within each suite.

|Run|Reward|Seconds|MiB|Regimes exceeding ≥2 caps|
|---|---:|---:|---:|---:|""")
for key in controls+oracle:
    s=(d/(key+'.log')).read_text()
    reward=float(re.search('reward=([01].0)',s)[1])
    assert reward==float(key in oracle)
    m=re.search(r'real\s+(\d+)m([0-9.]+)s',s)
    seconds=60*int(m[1])+float(m[2])
    peak=int(re.search('peak=(\\d+)',s)[1])/2**20
    assert seconds<120 and peak<3072
    fails='—'
    if key not in controls[:2]:
        runs[key]=json.loads(next(x for x in s.splitlines() if x.startswith('{')))
        fails=sum(x>=2 for x in runs[key]['failures'])
    else:
        assert 'no balanced shortlist' in s
    p(f'|{key}|{reward}|{seconds:.3f}|{peak:.2f}|{fails}|')
assert runs['dev1']==runs['dev2'] and runs['stress1']==runs['stress2']
metrics=['Mu','Beta','Covariance','Brier','Shortlist','Tail']
for k,axis in enumerate(['pooled','worst']):
    p(f'\n## {axis.title()} continuous limits\n\nHeadroom is 100 × (1 − error / limit). Worst uses the maximum of the 12 regime means for each metric.\n')
    p('|Metric|Limit|Dev|Headroom|Fresh|Headroom|\n|---|---:|---:|---:|---:|---:|')
    for i,name in enumerate(metrics):
        line=f'|{name}|{limits[k][i]}|'
        for key in oracle[::2]:
            val=runs[key][axis][i]
            h=100*(1-val/limits[k][i])
            assert 15<=h<=24,(key,name,h)
            line+=f'{val:.6f}|{h:.2f}%|'
        p(line)
p('''\n## Outcome and discrete safety checks

Signed safety distances use native units. These event and zero boundaries are separate from the six binding error budgets. The deployment floor is 20 out of 96, the overall harm ceiling is 4 out of 96 and the local ceiling is 1 out of 8. All 96 folds in each successful run passed finite, shape, range, spectral support and balanced coverage checks.

|Run|Mean gain ≥0|Worst gain ≥−0.04|Deployments|Harm|Max local harm|
|---|---:|---:|---:|---:|---:|''')
for key,r in runs.items():
    y=np.array(r['records'])
    p(f"|{key}|{r['pooled'][6]:.7f}|{r['min_gain']:.7f}|{int(y[:,:,7].sum())}|{int(y[:,:,8].sum())}|{int(y[:,:,8].sum(1).max())}|")
p('''\n## Controls

The untouched runner and a separate robust program both passed their interface checks. Only runner.py feeds the grader, so both left the default constant teacher in place and failed balanced coverage. Static inversion uses the nominal pseudoinverse and a reference centroid contrast. The strong implementation pools robustly clipped and per-epoch covariance, uses constrained spatial filtering with iterative residual reweighting, projected-noise Wiener attenuation and a regularized supervised discriminant with a motor prior. A second attenuation setting trades some waveform error for lower covariance error. No control uses test information.

|Pooled|Mu|Beta|Covariance|Brier|Shortlist|Tail|
|---|---:|---:|---:|---:|---:|---:|''')
for key in controls[2:]:
    p('|'+key+'|'+''.join(f'{v:.6f}|' for v in runs[key]['pooled'][:6]))
p('\n|Regime|Strong control over limits|\n|---|---|')
strong=runs[controls[3]]
count=sum(x>=2 for x in strong['failures'])
assert count>=4 and sum(np.array(strong['pooled'][:6])>limits[0])>=2
for i,row in enumerate(np.array(strong['records']).mean(1)):
    p(f"|{i}|"+(', '.join(np.array(metrics)[row[:6]>limits[1]]) or 'None')+'|')
(d/'A-REPORT.md').write_text('\n'.join(report)+'\n')
status=dict(status='ready_for_b',task_id=seed['task_id'],subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['Bilateral source recovery under EEG montage and artifact shift','Shrinkage log covariance and teacher confidence gating','Balanced augmentation with validation abstention and paired subject-disjoint harm checks'],wrong_controls_failed=len(controls),strong_baseline_failed_regimes=count)
(d/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
