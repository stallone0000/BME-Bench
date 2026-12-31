from pathlib import Path
import ast,hashlib,json,math,re,sys,subprocess
from show import read
a=Path.cwd()
t=a.parents[1]/'tasks'/a.name
r=a/'r2'
seed=int((r/'validation.seed').read_text())
ceil=ast.literal_eval((t/'tests/workloads.py').read_text().split('CEILINGS = ')[1].split('REGIMES =')[0].strip())
contract=(t/'environment/CONTRACT.md').read_text()
for k,row in ceil.items():
    assert '| '+k+' | '+' | '.join(map(str,row.values()))+' |' in contract
for key,v in ceil['Pooled'].items():
    assert v<sum(q[key] for k,q in ceil.items() if k!='Pooled')/4
subprocess.run(['sha256sum','-c',str(r/'frozen.sha256')],cwd=t,check=True)
bad=['r1_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop']
runs=['oracle-dev',f'oracle-{seed}','oracle_repeat-dev',f'oracle_repeat-{seed}']+[b+'-dev' for b in bad]
subprocess.run([sys.executable,'r2/proof.py',*runs],check=True)
report={}
hrs=[]
runtime=[]
rss=[]
table=[]
for name in runs:
    p=r/name
    d,val=read(name)
    oracle=name.startswith('oracle')
    assert d['reward']==float((p/'reward.txt').read_text())==float(oracle)
    tm=re.search(r'real\s+(\d+)m([\d.]+)s',(p/'run.log').read_text())
    wall=int(tm[1])*60+float(tm[2])
    assert wall<600
    fails=[c['name'] for c in d['cases'] if not c['passed']]
    missed=[k for k,metrics in val.items() if k!='Pooled' and any(metrics[m]>ceil[k][m] for m in metrics)]
    margin={k:{m:100*(1-v/ceil[k][m]) for m,v in metrics.items()} for k,metrics in val.items()}
    if oracle:
        assert d['counts']==dict(total=47,**{'pass':47},fail=0)
        hrs.extend(h for row in margin.values() for h in row.values())
        runtime.append(wall)
        rss.append(d['rss_kib']['total'])
    if name!='nop-dev':
        assert len(val)==5 and len(d['cases'])==47
        if not oracle:
            assert len(fails)==(8 if name.startswith('strong_') else 25)
            assert len(missed)==4
            assert all('_'+m in ' '.join(fails) for m in ['L']) and all(c['passed'] for c in d['cases'] if 'value' not in c.get('metrics',{}))
    report[name]=dict(reward=d['reward'],counts=d['counts'],elapsed_sec=d['elapsed_sec'],wall=wall,rss_kib=d['rss_kib']['total'],failed=fails,missed_regimes=missed,values=val,headroom_pct=margin)
    table.append(f"| {name} | {d['reward']} | {d['counts']['pass']}/{d['counts']['total']} | {wall:.3f} | {len(missed) if val else 'skipped'} |")
print(min(hrs),max(hrs),600/max(runtime))
assert min(hrs)>=15 and max(hrs)<=24 and max(runtime)<=150
for key in ['dev',str(seed)]:
    assert report['oracle-'+key]['values']==report['oracle_repeat-'+key]['values']
(r/'verified.json').write_text(json.dumps(report,indent=2)+'\n')
head=[min(hrs),max(hrs)]
s=json.loads((r/'r1-status.json').read_text())
s.update(status="ready_for_b",round=2,
         real_system_mechanisms=[
             "five-scale causal scalp EEG dequantization",
             "unobserved paired ADC timing and range changes across anatomical groups",
             "shared disturbance modulating lane changes and contact resets",
             "pickup, monitor leakage, impulsive measurements and full zone dropout",
             "physical amplitude bounds and error power on readout transitions"],
         validation_seed=seed,dev_seed=33481701,repeat_metrics_identical=True,
         continuous_limits=25,headroom_pct=head,runtime_margin=600/max(runtime),
         peak_rss_mib=max(rss)/1024,verification="r2/verified.json",
         r1_winner_reward=report['r1_winner-dev']['reward'],
         wrong_controls_failed=len(bad),strong_baseline_failed_regimes=len(report['strong_competent_baseline-dev']['missed_regimes']))
s.pop('r0_winner_reward',None)
rows=[]
for k,axes in ceil.items():
    for m,limit in axes.items():
        x,y,win,gp=[report[q]['values'][k][m] for q in ('oracle-dev',f'oracle-{seed}','r1_winner-dev','strong_competent_baseline-dev')]
        rows.append(f"| {k} | {m} | {limit} | {x:.6f} | {y:.6f} | {(1-x/limit)*100:.2f}% | {(1-y/limit)*100:.2f}% | {win:.5f} | {gp:.5f} |")
doc=f"""# Role A · Round 2 · {a.name}

**Ready for independent verification.** This is a CPU inverse problem on a synthetic acquisition system. It uses the upstream scalp partition, grouping, expansion, residual refinement and unshifted causal context described in PROVENANCE.md. I verified the prefetched commit {s['commit_sha']}. The ten upstream definitions in r2/source.log match the public abstract syntax trees exactly. Both public model files and the smoke input are identical to the Round 1 archive. The acquisition faults and the performance limits are benchmark constructs. No patient data or clinical validation is claimed.

## Why the old method fails

The Round 1 winner conditions on one shared pickup and a five-token path per electrode. It treats the reported sample order and scale as reliable and tracks independent contact gains. For the new recorder, 30 pairs of leads separated by 45 canonical positions share a hidden circular read offset and range setting. Their pairing crosses anatomical subtrees. Settings survive missing packets. A hidden episode raises both the reconfiguration rate and the reset probability for leakage from the three monitors. Broadband monitor evidence nearly disappears in blocks. A change of phase and range can then resemble a new local token, pickup state or contact. The same sample can support competing explanations. The 30 synchronous electrodes can also be lost.

An initial nine-lane pilot left enough redundancy for Gaussian spatial prediction to match the categorical predictor. Trials with smaller lanes, different monitor support and signal scales are retained separately. The final task uses small local signals against a stronger common background. Accuracy on retuned leads is explicitly scored. The oracle makes a first posterior from synchronized channels, evaluates joint offset and range evidence including reset uncertainty, revisits ambiguous pairs using confident leads, and updates token probabilities, gain moments and joint amplitude expectations on the aligned packet. It approximates the hidden rates, truncates pickup/root hypotheses and commits to a lane correction with uncertainty inflation. It receives exactly the public API. It neither trains on hidden data nor reads seeds.

The two Brier losses expose the tradeoff between forcing the common parent pattern and overcalling exceptions. W includes outages on the full cap. L measures contrast error power during actual reconfiguration, where smoothing away all local activity costs fidelity. A is subject to both physical bounds and penalizes simply taking the magnitude of mean coefficients. All five pooled ceilings are stricter than the corresponding averages of regime ceilings. No slack is transferred between axes. The scoring check in r2/check.py independently enumerates missing paths including the full-loss root distribution and uses the public decoder and regional operator. See r2/check.log.

## Final Docker runs

The immutable task manifest is in r2/frozen.sha256. Development uses seed base 33481701. I sampled the held-out base {seed} after freezing, changing only the seed base in the private test copy. Each suite contains 80 recordings of 24 one-second packets and separate probes. The parent keeps truth and sends only one packet at a time over IPC. All runs used the prescribed temporary ARM64 image, no network, two CPUs, four explicit thread caps of two, a 3 GiB memory limit and automatic removal. Time below is wall time for test.sh including startup and shutdown. The slowest oracle has {600/max(runtime):.2f}× time margin against 600 s. Maximum oracle RSS sum is {max(rss)/1024:.2f} MiB. Both oracle reruns match all floating-point metrics exactly.

| Run | Reward | Passed | Wall s | Regimes missed |
|---|---:|---:|---:|---:|
{chr(10).join(table)}

The archived winner and both simpler implemented controls pass the 22 functional, physical and resource checks and fail all 25 continuous gates. The strong baseline passes 39 of 47. It exceeds L in each regime, F in reseating and combined disruption, and L and F pooled. Its closest local miss is impulses at 0.94713 against 0.9451. These are development-suite controls. The oracle validation results support this particular held-out suite, with no claim that all possible random suites have the same margins.

The archived winner is recovered from the successful execution log with r2/recover.py, including the final removal of compilation. See a-controls/r1_winner/README.md. The strong control uses a multiscale Gaussian covariance predictor from synchronous observations, a two-component contact model, matched broadband or in-band lane evidence with temporal carry, and the categorical tree with joint gain updates. The decoupled control separately tracks gains using out-of-band observations and scores the full tree. The standalone control runs a complete robust projection and greedy multiscale adapter through the class. The untouched nop raises the starter exception. Raw checks, scores, reward files and logs are in each r2 run directory. The machine summary is r2/verified.json. The r2/development folders use provisional checks and do not count as final gate results. Run logs include in-container hashes. The audit in r2/proof.py matches these against the task and control bytes, allowing only the seed substitution for validation.

## Continuous losses

Headroom is 100 × (ceiling − loss) / ceiling. Range over both suites is {head[0]:.3f}% to {head[1]:.3f}%. Controls use the development suite.

| Regime | Axis | Limit | Dev | Fresh | Dev margin | Fresh margin | R1 winner | Strong |
|---|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

## Reproduction

From this authoring directory build the image with bash r2/final-build.sh. Use ./run.sh oracle dev and ./run.sh oracle {seed} and the corresponding oracle_repeat labels. Each control takes its directory name and dev as arguments. Run bash r2/check.sh for independent risk checks. Run python3 r2/report.py after all nine runs. Remove the temporary tag after use. The public digest list is PUBLIC-HANDOFF.md. The previous B and C documents refer to Round 1 only.
"""
(a/'A-REPORT.md').write_text(doc)
(a/'A-STATUS.json').write_text(json.dumps(s,indent=2)+'\n')
