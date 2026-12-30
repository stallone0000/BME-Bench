from audit import *

check()
def wall(name):
    matches=re.findall(r'real\s+(\d+)m([\d.]+)s',(here/'results'/name/'log').read_text())
    assert len(matches)==2
    return sum(int(m)*60+float(s) for m,s in matches)
runs=['dev','fresh','fresh_repeat']
controls=['r0_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop']
dev,fresh,repeat=map(read,runs)
assert fresh['cohorts']==repeat['cohorts']
assert max(wall(r) for r in runs)<=150
r=[(here/'intro.md').read_text().rstrip(),'']
r+=['| Submission | Reward | Checks | Cohorts exceeding any worst ceiling | Solve + verify seconds |','|---|---:|---:|---:|---:|']
for name in runs+controls:
    d=read(name)
    count=d['counts']
    n=len(failed_regimes(d)) if d['cohorts'][0]['rna_response'] is not None else 'Incomplete'
    r.append(f"| {name} | {d['reward']} | {count['pass']}/{count['total']} | {n} | {wall(name):.2f} |")
r+=['','Each solver was installed in a fresh ARM64 container with two CPUs and no network. Wall times sum both timed shell commands and include compilation, imports and smoke where used. The static control needed a detach before converting an attention tensor to NumPy in the smoke call. Its recorded score is the full rerun after that fix. No installation failure is counted as a rejection.','',
    '| Control | RNA | ATAC | RNA sensitivity | ATAC sensitivity | Contrast | Assay |','|---|---:|---:|---:|---:|---:|---:|']
for name in ['dev']+controls[:3]:
    d=read(name)
    r.append('| '+name+' | '+' | '.join(f"{m['pooled']:.7f}" for m in fidelity(d).values())+' |')
r+=['','The preceding values are pooled. The dense-path baseline buys lower sensitivity error at the cost of trajectory, contrast and decoded fidelity. The following counts compare each individual cohort mean to the worst-cohort ceiling for each axis, without using the pooled bound as a per-cohort test.','']
for name in controls[:3]:
    d=read(name)
    r.append(f"* {name} fails {sum(v>cap for _,_,cap,v,_ in locks(d))} of 12 fidelity limits. Affected cohorts include "+', '.join(failed_regimes(d))+'.')
r+=['','## Calibration and generalization','',
    'The first pilot used the original ceilings for the five previous measures and provisional contrast limits. Those pilot rewards are superseded. Development seeds 571001–571012 and calibration seeds 829101–829112 informed the final limits. Some initial worst-case margins on the calibration set were below 15%. The final thresholds and task files were frozen in r1/frozen.sha256 before drawing the independent validation prefix in r1/fresh-seed. The only change in r1/fresh is replacement of the twelve seeds with 99178301–99178312. This regenerates counts, latent states, noise, projection vectors and held-out heads. The regimes and nominal gains stay fixed. The development cohort records match the pilot exactly. The independent validation run and its repeat also match exactly. These are empirical guarantees for the tested draws.','',
    'Room is 100 × (1 − error / ceiling). All comparisons use full precision. The table shows rounded values.','',
    '| Measure | Lock | Ceiling | Dev | Room | Fresh | Room |','|---|---|---:|---:|---:|---:|---:|']
rooms=[]
for (k,l,cap,x,hr),(kk,ll,cc,y,fr) in zip(locks(dev),locks(fresh)):
    assert (k,l,cap)==(kk,ll,cc)
    rooms.extend([hr,fr])
    r.append(f'| {k} | {l} | {cap:g} | {x:.8f} | {hr:.2f}% | {y:.8f} | {fr:.2f}% |')
r+=['','The discordant assay regime is the worst on all six measures in development and validation. A low-error cohort cannot offset a violation there. Each results.json also lists all twelve individual cohort means.','']
for name in runs:
    d=read(name)
    m=d['metrics']['resource']
    rss=m['est_total_peak_rss_mib']
    r.append(f"* {name} used {rss:.1f} MiB estimated peak RSS ({100*(1-rss/2048):.2f}% room). The verifier reported {d['elapsed_sec']:.2f} seconds. Including setup leaves {600/wall(name):.2f}× runtime headroom.")
r+=['','## Reproduction and handoff','',
    'Run commands from the benchmark root. Raw logs and Harbor-format rewards are in r1/results. The fresh copy is regenerable with the seed script. The original Round 0 handoff is retained in r1/r0. B-REPORT.md and C-REPORT.md describe the earlier task. Role B should use the new public contract as the independent specification.','',
    '```bash','set -eu',f'id={auth.name}','a=authoring/$id/r1','docker build -t bmebench-a-$id:r1 tasks/$id/environment',"trap 'docker rmi -f bmebench-a-$id:r1 || true' EXIT",'$a/check','$a/run oracle replay_dev','$a/run oracle replay_fresh "$PWD/$a/fresh"','for c in '+' '.join(controls)+'; do $a/run "$c" replay_"$c"; done','python3 -B "$a/audit.py"','```','',
    'The audit checks saved release evidence against frozen hashes, derives both sets of limits from cohort summaries and verifies the archived reproduction. The commands above write extra runs under replay_* to preserve the release evidence. The visible files have no hidden cohorts or provenance identifiers. The upstream license is in tests/LICENSE.']
(auth/'A-REPORT.md').write_text('\n'.join(r)+'\n')
manifest='\n'.join((here/'frozen.sha256').read_text().splitlines()[:8])
(auth/'PUBLIC-HANDOFF.md').write_text('''# Public handoff for Round 1

The complete public file set is listed below. Hashes use SHA-256 over file bytes relative to the task root. The environment contains only the contract, build recipe, frozen operators, extension points and a small shape and dtype check. The contract specifies the replay, all probes and all limits. The upstream license remains in the verification package outside the workspace.

```
'''+manifest+'\n```\n')
s=json.loads((here/'r0/A-STATUS.json').read_text())
s.update(round=1,status='ready_for_b',real_system_mechanisms=[
'Joint and conditionally clamped paired diffusion profiles with bounded feedback',
'One shared bipartite graph committed for three lanes and five noise levels',
'Independent local derivative and state verification on evolved inputs',
'Late conditional contrast and RNA and chromatin assay decoding'],
    wrong_controls_failed=len(controls), strong_baseline_failed_regimes=len(failed_regimes(read(controls[1]))),
    rewards={name:read(name)['reward'] for name in runs+controls},
    r0_reproduction_reward=read('reproduction')['reward'],fidelity_headroom_pct=[round(min(rooms),2),round(max(rooms),2)],
    min_runtime_factor_including_setup=round(min(600/wall(name) for name in runs),2),evidence='r1/results')
(auth/'A-STATUS.json').write_text(json.dumps(s,indent=2)+'\n')
