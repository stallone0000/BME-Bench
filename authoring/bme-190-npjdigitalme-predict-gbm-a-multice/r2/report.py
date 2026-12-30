from verify import *
import hashlib
dev=cases['dev1']
fresh=pop
fresh['cases']=[q for k in validation for q in cases[k+'1']['cases']]
seeds=[965129371,20495183,472021611,593725217,1545331978,2971137266]
report=(r/'intro.md').read_text()+'''
The initial holdout after freezing the grader was 965129371. Three additional independent offsets (20495183, 472021611 and 593725217) were fixed together before further testing. The original fixed small-cavity expansion left only 14.32% headroom on distortion transport over these 640 patients. In a paired sensitivity experiment, the reference used an expansion amplitude varying from 0.15 to 0.17 with equivalent cavity radius. All five pooled errors decreased. Across these four comparison cohorts the minimum population margin increased to 16.53%, with the maximum at 22.79%. Both variants had 12 individual cohort margins outside 15–24% in 100 comparisons. The full comparison is in r2/prior_comparison.log.

I adopted the size-dependent prior. On 1545331978 the patient limit failed for compound subject 017 despite passing every mean. Extra iterations alone raised the joint error from 1.129 to 1.138. The large image residual indicated unmodelled signal compression. The final reference retries fits whose robust objective exceeds 0.0005 per sampled point. It uses a bounded phase parameterization and stronger spatial regularization in this fallback. The corrected case scored 0.751 on the joint error. The entire panel was reevaluated.

The final independent test used a new offset of 2971137266, drawn after the last solver change. The other five panels were used in reference selection or diagnostics. All six are reported separately. No grader, cap, generator or public file changed during these comparisons. The final reference was rerun twice per cohort in clean containers. A previous private launcher was edited while executing and reported a shell parsing error on return from Docker. Those development logs were excluded from final verification. The standalone control was repeated with the final reference. The other four controls are independent of solution files. The validation driver changes only the master seed. All patient seeds, including retries, are disjoint across development, calibration and validation. Each cohort contains 40 patients in each of four regimes. Accuracy uses unrounded float64 means. No case is dropped after inference.

'''+(r/'controls.md').read_text()+'''
| Run | Reward | Checks | Failed regimes | Failed ceilings | Displacement mm | Target mm | Log J | Strain | Transport | Seconds | RSS MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
'''
for name,d in cases.items():
    su=d['summary']
    fail=sum(k.startswith('regime_') and not f['passed'] for k,f in d['families'].items())
    row=[name,su['reward'],str(d['counts']['pass'])+'/203',str(fail)+'/4',str(sum(x<0 for x in vals(d).values()))+'/25']
    row+=['%.6f'%x for x in d['aggregates']['Pooled']['means'].values()]
    report+='| '+' | '.join(map(str,row+[su['elapsed_sec'],su['peak_rss_mib']]))+' |\n'
report+='''
The winner, strong and decoupled controls passed all integrity, evaluator unit, replay and invariance checks. Their failure is numerical. The winner also misses the three unchanged Round 1 pooled definitions at their original limits of 0.171 mm, 0.198 mm and 0.0175. Two-way transport and strain have no identical prior comparison. Standalone and untouched have identical non-resource records.

| Regime | Winner displacement mm | Strong displacement mm | Strong failed axes |
|---|---:|---:|---|
'''
labels=['Displacement','Target','Log J','Strain','Transport']
for scope in ag:
    if scope=='Pooled':continue
    w,b=[cases[k]['aggregates'][scope] for k in controls[:2]]
    missed=', '.join(label for label,x in zip(labels,b['headroom_pct'].values()) if x<0)
    report+='| %s | %.6f | %.6f | %s |\n'%(scope,w['means']['displacement_mm'],b['means']['displacement_mm'],missed)
report+='''
## Continuous accuracy locks

Headroom is 100 × (1 − error / ceiling). The combined column covers all 960 non-development patients in the six panels, 240 per regime. The blind column shows the 160-patient independent confirmation separately. It is also included in the combined column. Each cohort has equal size. Validation means therefore average the six per-cohort means. The binary reward is checked independently within every 160-patient cohort. Below the table the individual margins show how far particular draws move from the population average. Both complete runs of each population returned identical non-resource records. The 203 checks comprise four integration checks, six direct evaluator tests, six replay and invariance tests, 160 full patient checks, 25 mean ceilings and two cohort resource and safeguard checks.

| Scope | Axis | Ceiling | Dev | Margin | Combined | Margin | Blind | Margin |
|---|---|---:|---:|---:|---:|---:|---:|---:|
'''
for k in ag:
    for label,(m,cap) in zip(labels,ag[k]['ceilings'].items()):
        row=[k,label,str(cap)]
        for d in [dev,fresh,cases["testset-1"]]:
            v=d['aggregates'][k]
            row+=[f"{v['means'][m]:.7f}",f"{v['headroom_pct'][m]:.3f}%"]
        report+='| '+' | '.join(row)+' |\n'
report+='''
## Per-seed validation margins

All figures below are percentages. A dagger marks an individual result outside the requested 15–24% band. These variations are reported even when the corresponding cohort passes.
'''
report+='\n| Scope | Metric | '+' | '.join(map(str,seeds))+' |\n|---|---|'+ '---:|'*len(seeds)+'\n'
for scope in ag:
    for label,m in zip(labels,ag[scope]['means']):
        row=[scope,label]
        for cohort in validation:
            x=vals(cases[cohort+'1'])[scope,m]
            row.append(f'{x:.3f}'+('†' if not 15<=x<=24 else ''))
        report+='| '+' | '.join(row)+' |\n'
report+='''

## Individual cohort ranges

| Seed | Accuracy margins | Physical and patient limits | Full passes |
|---|---:|---:|---:|
'''
for label,run in zip([684127,*seeds],['dev',*validation]):
    d=cases[run+'1']
    ls=list(vals(d).values())
    h=[margin(safeguards(d)[k],k) for k in bounds]
    report+=f'| {label} | {min(ls):.3f}–{max(ls):.3f}% | {min(h):.3f}–{max(h):.3f}% | 2/2 |\n'
report+='''
## Every-patient exclusions

The determinant floor uses 100 × (1 − floor / observed minimum). The joint patient error is the norm of the maximum absolute coverage error, target RMS and global displacement RMS divided by their respective scales. The single unit-ball constraint applies to every patient. Exact accounting tolerances and strictly positive cell orientation are correctness conditions.

| Extreme | Limit | Dev | Margin | Combined | Margin | Blind | Margin |
|---|---:|---:|---:|---:|---:|---:|---:|
'''
for k,cap in bounds.items():
    row=[k,('≥ ' if k=='j_min' else '≤ ')+str(cap)]
    for d in [dev,fresh,cases["testset-1"]]:
        x=safeguards(d)[k]
        row+=[f'{x:.7g}',f'{margin(x,k):.3f}%']
    report+='| '+' | '.join(row)+' |\n'
for k in ('min_tet_ratio','max_cov_err','mass_tot_err','mass_bin_err','cov_cons_err'):
    report+='\n'+k+' measured '+' and '.join('%.7g'%safeguards(d)[k] for d in (dev,fresh))+' on dev and validation respectively.\n'
report+=f'''
Across development and the combined validation population, the 25 continuous gates have {min(population):.3f}% to {max(population):.3f}% headroom. Individual cohort margins ranged from {min(all_margins):.3f}% to {max(all_margins):.3f}%. The per-seed 15–24% goal was missed in {sum(len(x) for x in failures.values())} of the 150 non-development comparisons. The slowest of the fourteen final oracle runs took {time_max:.3f} s in the verifier, giving {600/time_max:.3f}× against the 600 s task budget and {585/time_max:.3f}× against the 585 s process timeout. These timings are specific to the shared ARM64 host. The independent physics checks in r2/validation/output.log exercise a missed fold, determinant-preserving shear, rigid rotation invariance, clamping, collisions and splitting, four directional derivative comparisons and all 1120 truth inverses across r2/validation, r2/extra_validation, r2/confirm_validation and r2/final_validation.

## Reproduction

From this private directory run `bash r2/rebuild.sh`. This uses the required tag `bmebench-a-{a.name}:r2`. Run `bash run2.sh r1_winner original original` and `python3 -B r2/compare.py` to establish historical identity. For the final controls use `bash run2.sh r1_winner r1_winner` and `bash r2/baselines.sh`. Run `bash r2/dev.sh`, `bash r2/recheck.sh`, `bash r2/panels.sh panel2`, `bash r2/panels.sh panel3`, `bash r2/panels.sh panel4`, `bash r2/panels.sh confirm`, `bash r2/panels.sh testset`, `bash run2.sh patient final_validation`, `bash run2.sh confirm_check confirm_validation`, `bash run2.sh check validation` and `bash run2.sh extra extra_validation`. Run `python3 -B r2/verify.py` to check rewards, regime failures, sample counts and replay identities and print every margin exception. The launcher names each container, installs a cleanup trap, uses automatic removal, two CPUs, all four thread caps, 3 GiB memory and no network. Winner replay on the revised suite uses the performance core pool within that quota. Remove the tag with `docker rmi -f bmebench-a-{a.name}:r2 || true`.

Final logs are in r2 under the run names above. Experimental folders, including preliminary and interim, preserve earlier calibration and diagnostics. A preliminary full winner run was stopped when the reference inverse was corrected. Its partial log is excluded. The private evidence index covers the final code, raw results and controls. The public hash manifest is PUBLIC-HANDOFF.md. Previous B and C reviews concern Round 1.
'''
(a/'A-REPORT.md').write_text(report)
status=json.loads((a/'r1/A-STATUS.json').read_text())
status['primary_all_25_in_band']=not failures['dev'] and not failures['testset-']
status['safeguard_exceptions_pct']={run:{k:round(x,5) for k in bounds if not 15<=(x:=margin(safeguards(cases[run+'1'])[k],k))<=24} for run in ['dev',*validation]}
status['all_seed_margins_in_band']=not any(failures.values())
status.update(status='ready_for_b',round=2,real_system_mechanisms=['Rigid packet pose and phase-density coupling with crossed scan histories','Bidirectional MRI registration, finite strain and full-grid orientation','Irreversible equal-volume preoperative planning','Reciprocal target and recurrence transport with conserved mass and joint patient error'],controls={k:cases[k]['summary']['reward'] for k in controls},oracle_rewards={k:cases[k]['summary']['reward'] for k in oracles},continuous_margin_pct=[round(min(primary_margins),4),round(max(primary_margins),4)],all_runs_accuracy_margin_pct=[round(min(all_margins),4),round(max(all_margins),4)],safeguard_margin_pct=[round(min(primary_hard),4),round(max(primary_hard),4)],all_runs_safeguard_margin_pct=[round(min(hard),4),round(max(hard),4)],runtime_headroom=round(600/time_max,4),max_oracle_seconds=time_max,dev_seed=684127,fresh_seed=seeds[-1],fresh_pairs=160,additional_stress_seeds=seeds[:-1],stress_pairs=800,independent_confirmation_seed=2971137266,independent_confirmation_pairs=160,per_seed_margin_exceptions={k:{"/".join(m):round(v,5) for m,v in x.items()} for k,x in failures.items()},population_margin_pct=[round(min(population),5),round(max(population),5)],accuracy_ceilings=25,archived_matching_records=197,checks_per_run=203,deterministic_non_resource_records=True)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
files=[p for k in [*cases,'original','validation','extra_validation','confirm_validation','final_validation'] for p in (r/k).glob('*') if p.is_file()]
files.extend([a/'a-controls/patient.sh',a/'a-controls/check_final.py',r/'rebuild.sh',r/'holdouts_frozen.sha256',r/'intro.md',r/'controls.md',r/'testset.py',r/'testset.sha256',r/'confirm.py',r/'confirm.sha256',r/'prior_comparison.log',r/'panels.sh',r/'dev.sh',r/'baselines.sh',r/'report.py',r/'compare.py',r/'extract.py',r/'recheck.sh',r/'panel2.py',r/'panel3.py',r/'panel4.py',r/'holdouts.sha256',r/'fresh.py',r/'frozen.sha256',r/'winner.sha256',a/'run2.sh',r/'verify.py',r/'measure.py',a/'audit2.py',a/'PUBLIC-HANDOFF.md',a/'A-REPORT.md',a/'A-STATUS.json'])
files.extend((a/'a-controls'/(k+'.sh') for k in controls))
files.extend([a/'a-controls'/'round2_checks.py',a/'a-controls'/'planning.sh'])
for k in controls[:2]:files.extend(p for p in (a/'a-controls'/k).rglob('*') if p.is_file())
(r/'evidence.sha256').write_text(''.join(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p.relative_to(a))+'\n' for p in sorted(files)))
