"""Validate complete private Docker receipts and publish the Round 2 engineering report."""
from pathlib import Path
import ast,hashlib,json,re,subprocess,sys
a=Path(__file__).resolve().parent
task=a.parent.parent/'tasks'/a.name
out=a/'results/r2'
dev=15820391
val=int((a/'validation.seed').read_text())
assert dev!=val
for name in ['verify_replay','check_grounding']:
    subprocess.run([sys.executable,str(a/(name+'.py'))],check=True)
manifest=(out/'frozen.sha256').read_text()
assert (a/'PUBLIC-HANDOFF.md').read_text().split('```')[1].strip()=='\n'.join(manifest.splitlines()[:9])
assert {str(f.relative_to(task)) for f in task.rglob('*') if f.is_file()}=={v.split()[1] for v in manifest.splitlines()}
assert not any(f.is_symlink() for f in task.rglob('*'))
for row in manifest.splitlines():
    digest,name=row.split()
    data=(task/name).read_bytes()
    assert hashlib.sha256(data).hexdigest()==digest
    if name.startswith('tests/'):
        assert (a/'a-verifier'/Path(name).name).read_bytes()==data
    if not name.startswith('solution/'):
        assert not re.search(rb'github|arxiv|eegdm|/data/shared|https?://|zhousong|bme-181|ieeetbme',data,re.I)
def load(name):
    d=json.loads((out/(name+'.json')).read_text())
    log=(out/(name+'.log')).read_text()
    assert d==json.loads(log.split('BEGIN_JSON\n')[1])
    assert all(q not in log for q in ('Traceback','F00_verifier_crash','command not found','RuntimeWarning'))
    for f in ['reward','elapsed_ms','peak_bytes']:
        num=float(re.search(f'^{f} (.*)$',log,re.M)[1])
        assert d.get(f,num)==num
        d[f]=num
    assert d['reward']==float(d['counts']['fail']==0)
    if name.endswith('.archived'):
        return d
    assert d['suite_seed']==(val if '.val' in name else dev)
    assert d['families']['F01_integrity_and_antibypass']['fail']==0
    assert d['families']['F07_memory_and_runtime_budget']['fail']==0
    return d
arch=load('r1_winner.archived')
assert arch['reward']==1 and arch['counts']['pass']==82
runs={k:load('oracle.'+k) for k in ['dev1','dev2','val1','val2']}
for name,d in runs.items():
    assert d['reward']==1 and d['elapsed_ms']<=225000 and d['counts']['total']==58
    assert len(d['regime_means'])==4 and len(d['metrics'])==5
    other=runs[name[:-1]+'1']
    for key in ['metrics','families','regime_means']:
        assert d[key]==other[key]
    def checks(r):
        return [v for v in r['cases'] if not v['family'].startswith('F07')]
    assert checks(d)==checks(other)
wrong={k:load(k+'.dev') for k in ['r1_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop','open_loop']}
base=runs['dev1']
names=list(base['metrics'])
def failed(d):
    return {r:[k for k in names if scores[k]>base['metrics'][k]['regime_ceiling']] for r,scores in d['regime_means'].items()}
for key,d in wrong.items():
    assert d['reward']==0
    if key!='nop':
        assert len(d['regime_means'])==4
        assert d['families']['F03_hard_invariants_192_records']['fail']==0
        assert d['families']['F09_long_posterior']['fail']==4
for key in ['r1_winner','strong_competent_baseline']:
    assert sum(bool(row) for row in failed(wrong[key]).values())==4
stats=[]
all_hr=[]
for k in names:
    for group,field,cap in [('Pooled','pooled','pooled_ceiling'),('Worst','max_regime','regime_ceiling')]:
        limit=base['metrics'][k][cap]
        values=[runs[m]['metrics'][k][field] for m in ['dev1','val1']]
        hr=[100*(1-v/limit) for v in values]
        assert min(hr)>=15 and max(hr)<=24,(k,field,hr)
        stats+=['| '+k+' | '+group+f' | {limit} | '+ ' | '.join(f'{v:.6f} | {h:.2f}%' for v,h in zip(values,hr))+' |']
        all_hr.extend(hr)
rows=[]
for key in ['dev1','val1']:
    for r,v in runs[key]['regime_means'].items():
        margins=[100*(1-v[k]/base['metrics'][k]['regime_ceiling']) for k in names]
        assert min(margins)>=15 and max(margins)<=24,(r,margins)
        rows+=[f'| {key[:-1]} | {r} | '+' | '.join(f'{v[k]:.5f} ({h:.2f}%)' for k,h in zip(names,margins))+' |']
runtime=min(900000/d['elapsed_ms'] for d in runs.values())
print('Binding range',min(all_hr),max(all_hr),'runtime factor',runtime)
def checks_count(d):
    return str(d['counts']['pass'])+'/'+str(d['counts']['total'])
def elapsed(d):
    return d['elapsed_ms']/1000
def latency(d):
    return next(x['detail'] for x in d['cases'] if x['id']=='max_call')
def errors(d):
    return [max(ast.literal_eval(v['detail'].split('m S L H ')[1])) for v in d['cases'] if v['detail'].startswith('m S L H ')]
def numbers(seq):
    return ' | '.join(f'{v:.5f}' for v in seq)
doc = [f"""# Role A · Round 2 engineering report

## Verdict

All four final oracle runs earned 1.0. The replay earned 1.0 on the archived task and 0.0 on this one. The two-second smoother exceeded a quantitative ceiling in all four regimes. Each of the six controls earned 0.0. The slowest full oracle run had {runtime:.2f}× time headroom. Pooled and worst-regime margins span {min(all_hr):.2f}% to {max(all_hr):.2f}%.

The previous Role B report was read in full before editing. That report and Role C's earlier report apply to Round 1. The new tests here are Role A tests. Independent reconstruction and review by Role B remain pending.

## Signal path and intervention

The offline task retains the class entry points, 512-double code, independent worker processes, diffusion scheduler, reverse operator and waveform decoder. The upstream mapping and license note are in PROVENANCE.md. In check_grounding.py, all seven shared methods matched the pinned upstream abstract syntax trees after removing docstrings. The harness fits the upstream patch embedder on an independent calibration bank, draws the corrupted target with q_sample, uses p_mean_variance in the unclipped reverse pass, and scores physical voltages after inv_pca_decoder. One run measures 192 independent 30-second records, 5,760 one-second patches and 9,216,000 clean scalp samples.

Round 1 allowed a relay transition independent of the realized continuous trajectory. Here the same motion and neural variables that produce each voltage also accumulate in two correlated front-end monitors. Thresholding their noisy readings jointly affects polarity and an irreversible transfer to a second lead bank. Both clocks can cause updates, including at repeated labels. Both monitors integrate through outages. The next episode's observations thus change the inferred distribution of the continuous state in the preceding episode. Even a correct Gaussian calculation before switching needs to account for selection after switching. Gain recovery also depends on the unobserved age, bank, view and contact configuration.

The oracle preserves view and bank information separately in 384 of the 512 numeric entries. It conditions candidate intervals, integrates the bivariate threshold regions and propagates the effect of each outcome on the first two moments. A renewal graph includes both clocks, bank, polarity and the intervening readout. Lag moments include edges across resets and the terminal observation imposes no extra switching evidence. These new hardware dynamics are synthetic stressors. The benchmark makes no patient-safety or clinical performance claims.

Scalp reference, subspace, probability transport, pairwise positive semidefiniteness, deterministic reuse, directional covariance responses, time and memory are hard checks. Full-record smoothing is explicitly allowed. The structural constraints and the isolated compact interface are the resource and conservation requirements. The worker checks sample child processes at response boundaries. A malicious submission could evade those samples between responses.

## Independent calculations

The small calibration checker enumerates paths, constructs dense measurement covariances on retained samples and integrates conditional truncated moments of the second monitor given the first. The long-record checker uses a stacked state precision and a separate log-domain forward and backward graph. Its real-line quadrature differs from the oracle's correlation-angle integration and derivatives. Both compare all of m, S, L and H. They cover four sparse calibrations, one reused code and one full record per regime. Maximum error across those checks was {max(max(errors(d)) for d in runs.values()):.4g} against the public 2e-5 tolerance. Two records per regime also test the directional susceptibility of the mean.

See results/r2/crosscheck.second.log for extra comparisons on five small and four full recordings, including a two-patch unrestricted clock program. The short-case dense oracle differences were below 6e-12, graph versus dense below 9e-11 and full graph versus oracle below 3e-8. Both starter and solved smoke checks passed. No reference implementation, scoring fixtures or hidden seeds appear in the public payload.

## Frozen runs

The dev seed was {dev}. The fresh validation seed {val} was drawn after writing results/r2/frozen.sha256. The second run of each seed matches all scores, all families and every non-resource check detail exactly. Wall times include the verifier launcher. The workload runs on arm64 with two CPUs, a 3 GiB container cap, the four requested thread variables set to two at Docker launch and a single thread per numerical library during verification.

| Run | Reward | Passed | Wall s | Time factor | Sum peak RSS MiB | Cgroup peak MiB | Longest RPC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"""]
for name,d in runs.items():
    doc.append(f"| {name} | {d['reward']} | {checks_count(d)} | {elapsed(d):.3f} | {900/elapsed(d):.2f}× | {d['peak_rss_mib']:.2f} | {d['peak_bytes']/2**20:.1f} | {latency(d)} |")
doc.extend(["""
## Dual ceilings

Margin is 100 × (1 − score / ceiling). The worst score is the largest of the four regime means after applying the specified roots. Every individual regime is checked. The two pilot logs show the acquisition pilot and then the balanced development workload. The four programs vary early transfer, late transfer, common excursions and opposed excursions. Each contains four independent runs of each of twelve acquisition strata, including rhythm shifts, sharp transients, erasures, shared motion, negative AR correlation, delay asymmetry, bimodal clocks, bridged channels, two diffusion levels, burst anisotropy and compound interference. The generator uses no rejection by score or oracle-based normalization.

| Metric | Scope | Ceiling | Dev | Margin | Validation | Margin |
| --- | --- | ---: | ---: | ---: | ---: | ---: |""",*stats,"""
| Split | Program | Voltage | Detail | Gap | Spectrum | Uncertainty |
| --- | --- | ---: | ---: | ---: | ---: | ---: |""",*rows])
exposure=json.loads((out/'exposure.json').read_text())
doc.append("""
## Observed switch coverage

The standalone exposure audit replays the unchanged generator. It checks that the bank never returns to primary, all switches occur on renewals, age resets match expiry, gap samples are empty and clean voltages sum to zero. A switch borders an outage if at least one adjacent patch has no receiver observations. Every row contains 48 records with 576 seconds of complete receiver loss in total.

| Split | Program | Resets | Neural only | Simultaneous | Five-second bursts | Transfers | Transfers bordering outage | Polarity changes | Changes bordering outage |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |""")
for split,seed in [('dev',dev),('val',val)]:
    for r,v in exposure[str(seed)].items():
        assert v['records']==48 and v['gap_seconds']==576 and min(v.values())>0
        counts=' | '.join(str(v[k]) for k in ['resets','neural_only','both','long','tripped','unobserved_transfers','reversals','unobserved_reversals'])
        doc.append(f'| {split} | {r} | {counts} |')
doc.append(f"""
## Adversarial controls

verify_replay.py reads the actual Round 1 Harbor session, reconstitutes the two method bodies on the archived prefixes and applies both follow-up patches to eeg_recovery.py. The three resulting files are byte-checked against a-controls/r1_winner and hashed in results/r2/replay.sha256. Identical files passed the archived independent verifier ({checks_count(arch)}, {elapsed(arch):.3f} s, reward 1.0) and ran against the new model without an adapter.

The competent baseline tracks the new correlated thresholds, recovery profiles, delayed AR observations, both clocks, polarity, latch and uncertainty. It uses independent two-patch continuous windows with the exact stationary marginal at each restart. The static variant uses independent single-patch states. The standalone decoder treats all sources as absent and integrates the full target-only model. The open-loop control retains the correct prior joint switching rates conditional on labels and length but breaks dependence on the realized trajectory. The nop control leaves the starter unchanged.

| Control | Reward | Passed | Wall s | Regimes over limits | Voltage | Detail | Gap | Spectrum | Uncertainty |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |""")
for key,d in wrong.items():
    count=str(sum(bool(q) for q in failed(d).values()))+'/4' if d['metrics'] else 'unscored'
    scores=numbers([d['metrics'][k]['pooled'] for k in names]) if d['metrics'] else ' — | — | — | — | —'
    doc.append(f"| {key} | {d['reward']} | {checks_count(d)} | {elapsed(d):.3f} | {count} | {scores} |")
doc.append("""
Every implemented estimator passed structural checks on all 192 records and the process and integrity checks. Each missed all four full-record posterior audits. The open-loop control met every quantitative ceiling but failed eight exact checks, including all four long-record audits. The pooled waveform scores alone would miss this dependency. The unmodified starter failed the span requirement before quantitative scoring. For the two primary controls, the individual ceiling violations are listed below.

| Control | Program | Voltage | Detail | Gap | Spectrum | Uncertainty | Over limit |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |""")
for key in ['r1_winner','strong_competent_baseline']:
    for r,scores in wrong[key]['regime_means'].items():
        doc.append(f"| {key} | {r} | {numbers(scores.values())} | {', '.join(failed(wrong[key])[r])} |")
doc.append("""
## Audit trail

The full Docker logs and JSON results, frozen manifest, pilot measurements and reproduction instructions are in results/r2. Run python3 report.py to verify the evidence and regenerate this report. The public handoff contains only the public scope and nine file digests. The task tree has no symlinks or archives. A string scan checks both the public files and the hidden tests for project names, account names, paths, mirror addresses and URLs. The source citation and repository information stay private.
""")
(a/'A-REPORT.md').write_text('\n'.join(doc))
status=dict(status='ready_for_b',round=2,task_id=a.name,subdomain='T01_BSP',stack='neuro-signal',gpu_required=False,
            repo_url='https://github.com/wangsc18/eegdm',commit_sha='905f73db82d447555aba4e50eabba7496c169df9',
            real_system_mechanisms=['Upstream EEG patch and Gaussian diffusion round trip','Joint neural and motion integration with noisy threshold feedback','Irreversible backup lead transfer, polarity and gain recovery','Isolated compact codec with scalp and covariance checks'],
            wrong_controls_failed=len(wrong),strong_baseline_failed_regimes=4,
            strong_baseline_failed_multiple_axes_regimes=sum(len(z)>1 for z in failed(wrong['strong_competent_baseline']).values()),
            oracle_runs=len(runs),oracle_rewards=[d['reward'] for d in runs.values()],dev_seed=dev,validation_seed=val,
            old_winner_rewards=[arch['reward'],wrong['r1_winner']['reward']],min_runtime_factor=round(runtime,3),
            binding_headroom_pct=[round(min(all_hr),2),round(max(all_hr),2)],
            control_rewards={k:d['reward'] for k,d in wrong.items()},receipts='results/r2')
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
