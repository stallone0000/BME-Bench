from attest import *
import json
status={
'status':'ready_for_b','round':2,'task_id':a.name,'subdomain':'T05_CSB','stack':'compbio-gpu','gpu_required':False,
'commit_sha':'cf906e7ee3b721e850d87ef2bec154324b526993',
'dev_seed':dev,'validation_seed':fresh,'validation_seed_decimal':str(fresh),'scored_cells':41472,'cohorts_per_regime':18,
'oracle_rewards':{k:[oracle[k]['reward'],oracle[k+'2']['reward']] for k in ('dev','fresh')},
'wrong_controls_failed':len(wrong),'strong_baseline_failed_regimes':4,
'control_rewards':{key:j['reward'] for key,j in wrong.items()},
'control_failures':{key:j.get('failures','boundary') for key,j in wrong.items()},
'r1_winner_sha256':winner,'r1_archived_reward':1.,'r1_winner_reward':wrong['r1_winner']['reward'],
'all_headroom_pct':[round(min(margin),4),round(max(margin),4)],
'runtime_headroom_min':round(560/max(j['wall'] for j in oracle.values()),3),
'peak_oracle_rss_mib':max(j['resource_usage']['peak_rss_mib'] for j in oracle.values()),
'evidence':f'r2/*-{v}*','verifier_sha256':sha(src.encode()),'manifest':f'r2/{v}/manifest.sha256'}
def row(items):
    return '| '+' | '.join(map(str,items))+' |\n'
def table(head,rows):
    return row(head)+row(['---']*len(head))+''.join(row(line) for line in rows)+'\n'
def measures(obj,percent=False):
    return table(['Average',*metrics],[[k,*[(f'{values[m]:.2f}%' if percent else f'{values[m]:.6f}') for m in metrics]] for k,values in obj.items()])
intro=(r/'intro.md').read_text()
report=intro+f"""
## Frozen evaluation

The release snapshot is `r2/{v}/manifest.sha256`. The task was frozen before generating validation seed `{fresh}`. Development uses `{dev}`. Only the seed line in a temporary verifier copy changes for validation. The release runs use the ARM64 Docker image `bmebench-a-{a.name}:r2` with network disabled, 4 GiB memory, two CPUs and all four thread counts set to two. OpenMP waiting is passive. Wall time covers the complete test shell including interpreter startup and scoring. RSS is the Python process high water mark.

Both pairs of runs have exactly identical within-seed cohort scores. Each run also repeats the first scored call and checks both returned arrays. The reference has no access to the regime, seed or truth. Each score is compared in full precision. Headroom below is 100 × (1 − score/ceiling). Runtime margin uses 560 seconds.

"""
report+=table(['Run','Reward','Passed','Wall (s)','Margin','RSS (MiB)'],[[k,j['reward'],f"{j['counts']['pass']}/{j['counts']['total']}",j['wall'],f"{560/j['wall']:.2f}×",j['resource_usage']['peak_rss_mib']] for k,j in oracle.items()])
report+='### Ceilings\n\n'+measures(caps)
for key in ['dev','fresh']:
    report+=f'### {key.capitalize()} scores and headroom\n\n'+measures(oracle[key]['scores'])+measures(oracle[key]['margins'],True)
report+='## Negative controls\n\n'
report+=table(['Control','Reward','Wall (s)','RSS (MiB)',*regimes],[[k,j['reward'],j['wall'],j['resource_usage']['peak_rss_mib'],*[j.get('failures',{}).get(name,'—') for name in regimes]] for k,j in wrong.items()])
report+='The last five columns count failed ceilings out of five. Every scored control cleared the boundary, integrity, validity, deterministic repeat and resource checks. The unmodified starter reaches its unimplemented method at the boundary.\n\n'
for key,j in wrong.items():
    if 'scores' in j:
        report+=f'### {key}\n\n'+measures(j['scores'])
report+=f"""## Reproduction

`run-r2.sh` takes a control name or `oracle`, an unused evidence suffix and an optional seed. For example, from the private task directory run `./run-r2.sh oracle recheck {fresh}` after building the tagged image from the task's environment directory. The archived replay uses the archived image contents under the same tag, built first. Each container has automatic removal and a cleanup trap. Raw release logs, JSON and reward files live under `r2/<control>-{v}/` and `r2/oracle-{v}-<run>/`. The separate archived replay is under `r2/r1_winner-archived/`. Run `python3 r2/attest.py {v}` to verify the release evidence against the frozen task, including the public table.

The manual Docker results are Role A evidence. Role B should independently verify the public contract and generator, then run its own evaluation. Historical B and C reports refer to Round 1. The source mapping and redistribution caveat remain in `PROVENANCE.md`.
"""
(a/'A-REPORT.md').write_text(report)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
