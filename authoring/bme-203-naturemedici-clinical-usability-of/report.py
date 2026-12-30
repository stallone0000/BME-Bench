"""Render only after the complete frozen evidence passes all checks."""
from pathlib import Path
from check_round import a,checks,controls,task,check
from hashlib import sha256
import json,re
rpt=check()
dev,held=[rpt[x]["metrics"] for x in ('dev1','fresh1')]
seed=json.loads((a/'seed_spec.json').read_text())
holdout=int(re.search(r'MASTER_SEED = (\d+)',(a/'r1-logs/fresh_populations.py').read_text())[1])
assert (task/'tests/populations.py').read_text().replace('MASTER_SEED = 37162819',f'MASTER_SEED = {holdout}')==(a/'r1-logs/fresh_populations.py').read_text()
axes=['Endpoint calibration','Survival','Cross-modal error','Optional tests']
def hrs(m):
    return m['pooled_headroom']+sum(m['safety_headroom'],[])
margins=hrs(dev)+hrs(held)
slow=max(rpt[k]['wall'] for k in checks)
report=(a/'architecture.md').read_text()+f'''
## Evidence and reproducibility

The independent archived solver trace was replayed from the original starter. The first partial reconstructions retained an experimental change that the solver had restored from backup. Those runs were stopped and excluded. The corrected replay in verify_recovery.py checks the command text against the logged shell commands, honors the restore and reproduces the three source files in a-controls/r0_winner byte for byte. The final sizes agree with item 74 of the trial log. Only the original compilation is needed. The final test invokes the original two methods without a compatibility adapter.

The first uniform RMS pilot admitted the 32-start control. We retained that control, improved the optimizer's cooling and restart policy and used mean squared discrepancy, the same units as the earlier single-cut task. We expanded to 12 studies per regime to reduce sampling variance. With uniform safety limits a secondary calibration suite (137587990) passed but individual margins ranged from 12.63% to 26.16%. The final published limits distinguish the acquisition and restricted-access regimes. These caps address different case mixes and effective numbers of active histories. The oracle has no regime label or numerical thresholds. Calibration files, including partial runs, are separate from the evidence below.

The frozen task hashes are in r1-logs/frozen.sha256. The development master seed is 37162819. The separate validation seed {holdout} was drawn after freezing the task. Only the generator's master seed changes, as verified by report.py. The edge probes are fixed. For each seed both cold runs matched on all scores and on a SHA-256 digest over every graded candidate audit and assignment. The four positive runs each evaluated 288 releases, 147,456 patients and 14,155,776 audit values. The maximum absolute audit error across these runs was {max(rpt[j]['metrics']['max_audit_error'] for j in checks):.3g}.

| Docker run | Reward | Checks passed | Test wall s | Peak RSS GiB | Failed safety regimes |
| --- | ---: | ---: | ---: | ---: | ---: |
'''
for key,x in rpt.items():
    m=x['metrics']
    n='infeasible' if m['invalid_trajectories'] else str(len(x['failed_regimes']))
    report+=f"| {key} | {x['reward']:.1f} | {x['passed']}/{x['total']} | {x['wall']:.3f} | {m['peak_rss_gib']:.4f} | {n} |\n"
winner=rpt['r0_winner']['metrics']
base=rpt['strong_competent_baseline']
report+=f'''
The winner passed every graded model hook and audit, with maximum error {winner['max_audit_error']:.3g}. It preserved the eight final masks on all 72 first releases and failed joint history conservation on all 72. Those studies could not advance. Continuous scores are unavailable for this control and for nop. The strong baseline and static control passed the graded audits and exact conservation. The strong baseline failed {len(base['failed_regimes'])} safety regimes. The functional bypass passed both continuous gates and failed execution hooks on all 576 graded calls.

## Pooled results

| Method | {' | '.join(axes)} |
| --- | ---: | ---: | ---: | ---: |
'''
for job in ('dev1','fresh1','strong_competent_baseline','decoupled_or_static','standalone_bypass'):
    report+=f"| {job} | "+' | '.join(f'{v:.6f}' for v in rpt[job]['metrics']['pooled'])+' |\n'
report+=f'''
The static control changes only the use of prior carry. Every comparison uses the same development patients and frozen weights except the held-out validation run. The bypass recomputes the exact audit with functional operations. This isolates the effect of enforcing actual use of the supplied network.

## Continuous headroom

Each entry below is 100 × (1 − score / ceiling) in percent. The table includes every regime separately. The raw scores, limits, failures, digests and timings can be checked in the individual r1-logs files. Both suites together span {min(margins):.3f}% to {max(margins):.3f}%. Wall time includes Python startup and the whole test script. The slowest positive run leaves {560/slow:.2f}× against 560 s and {600/slow:.2f}× against 600 s.

| Suite and scope | {' | '.join(axes)} |
| --- | ---: | ---: | ---: | ---: |
'''
for label,m in [('Development',dev),('Validation',held)]:
    for i,row in enumerate([m['pooled_headroom']]+m['safety_headroom']):
        report+=f"| {label} {('R'+str(i)) if i else 'pooled'} | "+' | '.join(f'{v:.2f}' for v in row)+' |\n'
report+='''
## Recheck

From this directory run python3 verify_recovery.py and python3 handoff.py. Build the environment with the exact tag in run.sh. Run ./run.sh dev1 dev2 fresh1 fresh2 r0_winner strong_competent_baseline decoupled_or_static standalone_bypass nop. The harness uses disposable network-disabled containers with two CPUs, the four required two-thread environment caps and a 3 GiB memory cap. Run python3 check_round.py to verify the saved evidence. It independently parses the public table, checks all 28 decisions for every feasible run and reconciles the pooled scores against the regime summaries. Remove the task image after testing. This is direct ARM64 Docker verification. Independent Role B verification remains pending.
'''
(a/'A-REPORT.md').write_text(report)
status=dict(status='ready_for_b',round=1,task_id=a.name,subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,
            repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=[
            'frozen multimodal attention and cross-decoding','paired historical data cuts with changing survival risk sets',
            'irreversible four-release allocation and exact joint test histories','cumulative final and revision imbalance with regime tail limits'],
            wrong_controls_failed=len(controls),strong_baseline_failed_regimes=len(base['failed_regimes']),
            rewards={key:x['reward'] for key,x in rpt.items()},headroom_pct=[min(margins),max(margins)],
            minimum_timeout_factor=560/slow,dev_seed=37162819,validation_seed=holdout,deterministic_repeats=True,
            evidence='r1-logs/evidence.json',manifest_sha256=sha256((a/'r1-logs/frozen.sha256').read_bytes()).hexdigest())
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
