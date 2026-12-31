"""Regenerate the private acceptance report from frozen Docker jobs."""
from pathlib import Path
import json, ast, math, subprocess

here=Path(__file__).resolve().parent
task=here.parent.parent/'tasks'/here.name
root=here/'r1/final'
names=['dev','validation','r0_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop']
axes='WVDSBZ'
literals=(task/'tests/run_verifier.py').read_text()
limits=ast.literal_eval(literals.split('LIMITS = ')[1].split('CONFORMANCE_TOL')[0])
table=(task/'environment/CONTRACT.md').read_text().split('| Pooled |')[1].strip().splitlines()
assert limits==[list(map(float,line.rstrip('|').split('|')[-6:])) for line in table]
for path,base in [('task',task),('controls',here)]:
    subprocess.run(['sha256sum','--quiet','-c',root/(path+'.sha256')],cwd=base,check=True)
for p in (task/'tests').iterdir():
    text=p.read_text().replace('COHORT = 167827','COHORT = 582021973')
    assert text==(root/'validation/tests'/p.name).read_text()
assert 'source replay byte comparison passed' in (root/'audit.log').read_text()
results={}
rewards={}
for name in names:
    path=root/name
    r=results[name]=json.loads((path/'results.json').read_text())
    rewards[name]=float((path/'reward.txt').read_text())
    assert rewards[name]==float(name in names[:2])
    assert 'fatal_error' not in r and r['families']['regimes']['total']==5
    assert not any('error' in c['detail'] for c in r['cases'])
    assert (path/'run.log').read_text().startswith('Interface OK')
    if name in ('dev','validation','standalone_bypass'):
        assert r['families']['regimes']['fail']==r['families']['aggregate_sla']['fail']==0
    if name in ('r0_winner','strong_competent_baseline','decoupled_or_static'):
        for fam in ['anti_bypass_and_hard_invariants','firmware_conformance','boundary_and_resource_budget']:
            assert r['families'][fam]['fail']==0,(name,fam)
        assert r['families']['regimes']['fail']>=4
    if name=='standalone_bypass':
        assert r['families']['anti_bypass_and_hard_invariants']['pass']==0

def records(r):
    return [c for c in r['cases'] if c['family']=='regimes']

def same_numbers(a,b):
    return all(a[k]==b[k] for k in axes)
for k,values in results['dev']['metrics'].items():
    assert same_numbers(values,results['standalone_bypass']['metrics'][k])
old=json.loads((here/'r1/dev/results.json').read_text())['metrics']
extra=json.loads((here/'r1/extra-alpha-dev/results.json').read_text())['metrics']
for k,v in results['dev']['metrics'].items():
    if not k[0].isdigit(): continue
    if k.startswith('0') and int(k[-1])>=5:
        ref=extra[k[:-1]+str(int(k[-1])-5)]
    else:
        ref=old[k]
    assert same_numbers(v,ref)
durations={n:results[n]['runtime_sec'] for n in names}
seconds=max(durations[n] for n in names[:2])
assert 4*seconds<1480
margins={}
regime_names=[c['name'] for c in records(results['dev'])]
for n in names[:2]:
    data=results[n]['metrics']
    for i,name in enumerate(regime_names):
        samples=[v for key,v in data.items() if key.startswith(str(i)+'_')]
        assert len(samples)==(10 if i==0 else 5)
        for k in axes:
            assert math.isclose(sum(v[k] for v in samples)/len(samples),data[name][k],abs_tol=1e-14)
    for k in axes:
        assert math.isclose(sum(data[g][k] for g in regime_names)/5,data['pooled'][k],abs_tol=1e-14)
    margins[n]={g:{k:100*(1-data[g][k]/l) for k,l in zip(axes,lim)}
                for g,lim in zip(['pooled']+regime_names,limits)}
    assert all(15<=v<=24 for v in margins[n]['pooled'].values())
    assert all(15<=v<=24 for row in margins[n].values() for v in row.values()),margins[n]
    assert next(c for c in results[n]['cases'] if c['name']=='repeatable')['pass']
assert (root/'repeat.log').read_text().count('waveform and telemetry bitwise equal')==2
report=['''# Round 1 engineering report

## Result and scope

The archived winner loses on reconstruction quality in all five regimes. It still passes the firmware probes and hard checks. The same entry point takes the same arguments. The changed measurement model removes the assumption that surviving samples are in the correct units and at the correct time. The oracle and controls run on the CPU-only ARM64 neuro-signal image with no model or data downloads.

The task uses the upstream 19-electrode cap, temporal and spectral patch embedding, temporal and anatomical convolution banks, cyclic regional mask, inter-window attention and projection. The starter matches the archived recorder byte for byte. See PROVENANCE.md for the verified source revision, extraction map and redistribution caveat. The signal phantom and fault model are benchmark extensions. This exercise makes no clinical performance claim.

## Why the reconstruction is coupled

The two circular buffers can start at different samples. Gain registers can persist or refresh independently. A common average constraint applies to all leads at the same physical instant. Copying the surviving archive literally can therefore force a large and incorrect common component into the gaps. The backup brings phase information but has an unknown scale per second, separate offsets in each feature, and sporadic gross errors. Calibrating it against a poor completion can absorb true neural activity into the inferred offsets.

The private reference ranks timing hypotheses with a cosine-domain Gaussian marginal and a log gain Jacobian. It evaluates close candidates with whole-cap firmware in temporal context. A Schur complement then couples continuous gain changes to source innovations and sensor contrasts under common average referencing. The robust packet fit profiles the affine nuisance parameters while differentiating through the repaired instrument. The final result respects the measured trace subspace, amplitude bounds and instantaneous reference. These inference choices stay private.

W targets missing waveforms. V charges for damaging synchronized surviving traces. D targets high-frequency detail and S targets 8–30 Hz amplitude even when phase is ambiguous. B penalizes spatial errors on longitudinal contrasts. Z checks the clean nonlinear representation. Pursuing a packet fit without accounting for impulses or offsets can distort the trace and the bipolar montage. Excessive regularization suppresses band activity and changes the derivative energy. The six pooled ceilings are each tighter than the corresponding average of the five regime ceilings.

## Verification

The previous B report was read before editing. The hidden verifier retains the independent firmware path and reference derivative probes, monitors calls on the actual module identities, and now checks the common pointer and bounded scale of every surviving trace. It independently recomputes telemetry. Every hard failure is fatal to reward. For each regime a partial sum divided by its full sample count is a lower bound because errors are nonnegative. Early termination only occurs when the regime cannot pass or a result is missing. Other regimes still run. Incomplete sets receive no pooled credit. Logs distinguish lower bounds from measured full means.

Each independent Docker job ran the installer, interface smoke and full test entry point. Containers used the assigned tag, automatic removal, two CPU quota, four thread variables set to two, 4 GiB memory, and disabled networking. The verifier pins one compute thread, monitors 3072 MiB peak worker RSS and has a 1480 second inner deadline inside the 1500 second task limit. The larger time budget accommodates 30 scored calls, replay and two boundary cases. The ordinary shared Python worker trust model applies. These checks do not constitute process isolation against malicious code.

| Candidate | Reward | Checks passed | Failed regimes | Seconds | Peak MiB |
|---|---:|---:|---:|---:|---:|''']
for n in names:
    r=results[n]
    report.append(f"| {n} | {rewards[n]:.1f} | {r['counts']['pass']}/{r['counts']['total']} | {r['families']['regimes']['fail']}/5 | {durations[n]:.2f} | {r['peak_rss_mib']:.1f} |")
report.append(f"""
The slowest oracle used {seconds:.2f} s. The inner deadline is {1480/seconds:.2f}× that runtime. Both full suites passed the replay test at relative tolerance 0.00001. A separate interleaved replay of the first recording from each cohort showed bitwise equality of waveform and telemetry (repeat.log). All 30 development metric vectors matched earlier independent executions exactly. The standalone control reproduced all the quality measurements but failed the identity hooks.

## Controls

- r0_winner uses the successful file-writing commands from the archived trajectory. See a-controls/r0_winner/README.md and proof.txt. Docker replay from the starter produces the installed modules byte for byte.
- strong_competent_baseline uses the same timing inference, full-record conditioned source model, robust affine packet profiling and nonlinear optimization. It commits to the initial marginal acquisition gains before fitting missing activity. V exposes that decision.
- decoupled_or_static uses timing evidence and a joint Gaussian gain/source estimate. It emits telemetry without nonlinear refinement of the waveform.
- standalone_bypass uses the complete oracle on a fresh equivalent instrument. This isolates actual instance use.
- nop leaves the shipped workspace untouched.

| Regime | Winner V, first record | Winner V lower bound | V ceiling | Strong failed axes | Decoupled failed axes |
|---|---:|---:|---:|---|---|""")
for i,g in enumerate(regime_names):
    v=results['r0_winner']['metrics'][f'{i}_{g}_0']['V']
    low=records(results['r0_winner'])[i]['detail']['lower_bounds']['V']
    failed=[' '.join(records(results[n])[i]['detail']['failed_axes']) for n in names[3:5]]
    report.append(f'| {g} | {v:.5f} | {low:.5f} | {limits[i+1][1]:.5f} | {failed[0]} | {failed[1]} |')
report.append('''
## Calibration and holdout

Initial development used cohort 167827. A preliminary check on 90611431 exposed instability in posterior alpha V and Z at five replicates. Those checks are calibration evidence only. The final design uses ten posterior-alpha replicates and five in each other regime, with equal regime weights. The final validation cohort 582021973 was run after freezing the revised contract. It changes source and sensor innovations, pointer trajectories, gain trajectories, packet drift, noise, and impulses while retaining nominal calibration and gap layouts. The limits describe these phantom families. Arbitrary new geometries or arbitrary seeds carry no guarantee.

Each cell shows the error followed by the percentage margin, computed as 100 times one minus error divided by its limit. Decisions use full precision.
''')
for n in names[:2]:
    report+=['### '+n.capitalize(),'','| Scope | W | V | D | S | B | Z |','|---|---:|---:|---:|---:|---:|---:|']
    for g,ms in margins[n].items():
        report.append('| '+g+' | '+' | '.join(f"{results[n]['metrics'][g][k]:.5f} ({ms[k]:.3f}%)" for k in axes)+' |')
    report.append('')
report.append('''## Reproduction and review

The final evidence is in r1/final. Each job includes results.json, run.log and reward.txt. See its README.md for replay instructions. The independent audit compares all six axes against NumPy, checks off-grid pointer and scale rejection and checks every threshold at equality and just above. Hash manifests cover both task files and control sources. PUBLIC-HANDOFF.md lists the six public files. The only public check is an interface smoke. Earlier B and C reports belong to the archived version. Role B should start from the refreshed public set.
''')
(here/'A-REPORT.md').write_text('\n'.join(report))
status=json.loads((here/'r0-history/A-STATUS.json').read_text())
status.update(status='ready_for_b',round=1,wrong_controls_failed=5,strong_baseline_failed_regimes=results[names[3]]['families']['regimes']['fail'],
              rewards=rewards,oracle_headroom_pct=margins,slowest_oracle_sec=seconds,minimum_runtime_factor=1480/seconds,
              evidence='r1/final',dev_seed=167827,validation_seed=582021973)
status['real_system_mechanisms'][3]='fixed scalp fields with time-varying source envelopes and common-average sensor noise'
status['real_system_mechanisms']+=['two-bank memory alignment and hidden gain trajectories','joint source and archive calibration under feature pedestal drift','common-pointer trace preservation']
(here/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
