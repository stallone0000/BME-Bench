from metrics import *
import subprocess,hashlib
base=Path.cwd()
task=base.parents[1]/'tasks'/base.name
dnames=['dev1','dev2','fresh1','fresh2']
wrong=['r1_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop']
names=dnames+['regression','regression2','regression3']+wrong
data={name:read(name) for name in names}
for name,d in data.items():
    assert d['reward']==float(name not in wrong)
    assert len(cases(d))==12
    if name!='nop':
        assert len(plans(d))==12
        assert d['counts']['total']==26
assert len(failed(data[wrong[1]]))>=4
assert all(x['charge_ok'] and x['safety_ok'] for x in plans(data[wrong[1]]).values())
assert [r['name'] for r in data['standalone_bypass']['cases'] if not r['passed']]==['probe_lookup_id_and_kernel']
assert all(v['passed'] for v in cases(data['standalone_bypass']))
assert all(row['policy_sha256']==plans(data['standalone_bypass'])[k]['policy_sha256'] for k,row in plans(data['dev1']).items())
def sig(d):
    return {k:{x:y for x,y in v.items() if x not in ('elapsed_sec','peak_rss_mib')} for k,v in plans(d).items()}
for name in ('dev','fresh'):
    assert sig(data[name+'1'])==sig(data[name+'2'])
    assert metrics(data[name+'1'])==metrics(data[name+'2'])
assert all(plans(data['dev1'])[k]['policy_sha256']!=x['policy_sha256'] for k,x in plans(data['fresh1']).items())
heads=[]; caseslack=[]; safety=[]; regime=[]
for name in dnames:
    a,b,c,_,e=limits(data[name])
    heads+=a;caseslack+=b;regime+=c;safety+=e
peak=max(runtime(data[name])[2] for name in dnames)
wall=600/max(runtime(data[name])[0] for name in dnames)
worker=60/max(runtime(data[name])[1] for name in dnames)
print('locked',min(heads),max(heads),'case',min(caseslack),max(caseslack),'safety',min(safety),max(safety),'runtime',wall,worker)
assert min(wall,worker)>=4
for name in ('regression','regression2','regression3'):
    vals,_,_,_,margins=limits(data[name])
    assert min(vals+margins)>=15 and max(vals+margins)<=24
    elapsed,slowest,_=runtime(data[name])
    assert 600/elapsed>=4 and 60/slowest>=4
for stage in ('preliminary','second','third'):
    def fixed(path):return [line for line in path.read_text().splitlines() if not line.endswith('/solution/fit.inc')]
    assert fixed(out/stage/'frozen.sha256')==fixed(out/'frozen.sha256')
    old='first' if stage=='preliminary' else stage
    digest=hashlib.sha256(Path(f'development/r2/{old}.inc').read_bytes()).hexdigest()
    assert digest in (out/stage/'frozen.sha256').read_text()
assert min(heads+safety)>=15 and max(heads+safety)<=24
assert min(caseslack)>=15 and max(caseslack)<=28
assert all(d['counts']['fail']==0 for name,d in data.items() if name not in wrong)
subprocess.run(['sha256sum','-c',str((out/'frozen.sha256').resolve())],cwd=task,check=True)
for script in ['handoff.py','check-contract.py','verify-replay.py']:
    result=subprocess.run(['python3',script],capture_output=True,text=True,check=True)
    (out/(script[:-3]+'.log')).write_text(result.stdout)
assert '120 random policies' in (out/'upstream.log').read_text()
status=json.loads(Path('history/r1/A-STATUS.json').read_text())
def bounds(v):return [min(v),max(v)]
status.update(status='ready_for_b',round=2,real_system_mechanisms=[
    'Calibrated stationary pencil beam with moving material-frame water-depth transport',
    'Three passes with feedback, exact charge conservation and finite pre-extraction refill capacity',
    'History-dependent transmission, irreversible tissue dose, cumulative heat and pathwise DVH'],
    wrong_controls_failed=len(wrong),strong_baseline_failed_regimes=len(failed(data[wrong[1]])),
    strong_baseline_failed_cases=sum(not x['passed'] for x in cases(data[wrong[1]])),
    rewards={k:d['reward'] for k,d in data.items()},archived_winner_original_reward=read('archive')['reward'],
    deterministic=True,oracle_headroom_pct=bounds(heads),individual_case_headroom_pct=bounds(caseslack),
    safety_headroom_pct=bounds(safety),runtime_headroom=wall,worker_headroom=worker,
    peak_worker_mib=peak,evidence='results/r2',validation_seed_offset=int((out/'fresh-offset').read_text()),
    task_manifest='results/r2/frozen.sha256',
    regression_only_individual_max_pct=max(max(limits(data[k])[1]) for k in ('regression','regression2','regression3')))
report=['# Round 2 hardening and verification','',
'**Ready for independent Role B verification.** This is one offline CPU planning task in T10_TDST. Earlier B and C reports refer to Round 1. The archived tasks are unchanged. The current suite extends the previous independent verifier and is supplied as Role A evidence.','',
'## Physical changes','',
'The stationary nozzle, couch reservations, material-frame wedge transport, measured depth table, exposure quadrature and hard dose-volume report are retained. The extraction audit rebuilt all five engine and calibration files byte for byte from the pinned checkout. PROVENANCE.md distinguishes the upstream components from synthetic phantom assumptions.','',
'The controller programs integer packets from a finite store. Each pass can inject a different amount after feedback. A shared parent must leave room for every child injection, have enough charge at extraction and permit exact emptying on every leaf. Siblings can overlap in wall time. They cannot trade inventory. Residual heat at the selected pulse end attenuates the transmitted fluence before the new incident load is deposited. A change to one command therefore changes the normalization of later dose columns on every descendant path. A zero command leaves the inventory unchanged after injection. The calibrated unit columns remain auditable for every scenario, including absent branches.','',
'The source model and thermal transmission law are engineering assumptions for a phantom. They have no device validation or clinical use. Both the physical recurrence and the pass balance rules appear in the public contract. The public smoke case has a single reservation.','',
'The private generator varies the fixed wedge and baseline drift, breathing asymmetry and latency, tight cooling intervals, distal heterogeneity, late breathing amplitude and compound disturbances. Each regime has two variants. Filter sensitivities vary with pass, slot and range, refills depend on observation, and trace order is shuffled with incidence. The development and validation suites share the generator and all thresholds. The frozen manifests differ only in the reference optimizer across the four validation rounds. The four controls independent of that optimizer used the same public files, image and verifier throughout. The standalone bypass was rerun with the final optimizer. All five controls ran against the same frozen verifier.','',
'## Replay of the actual winner','',
'The source log digest, ten verbatim edit commands and three materialized engine files are in a-controls/r1_winner. The installation skips intermediate diagnostics, preserving all file writes including one preceding a failed intermediate smoke test. The archived verifier scored 26/26. All 120 reported endpoints matched the original run exactly. The hashes of all three installed engine files match across versions. See results/r2/verify-replay.log.','',
'The previous solver relaxed all alternatives, progressively fixed leading columns, then used quantized coordinate sweeps, pair updates and randomized restarts. It accounted for path incidence and additive heat. It used incident weights as delivered fluence and had no inventory balance. Its timing and transport remain executable. All twelve submitted schedules violate the charge rules and fail dose ceilings even when those violations are ignored. The 72 paths end with 4 to 22 unspent packets. Target RMS spans 1.580 to 2.013 Gy against a 0.494 Gy ceiling. V95 is zero on at least one path in each case.','',
'## Methods and controls','',
'The reference starts with coupled dose forms, nonnegative active sets and column exchanges. It differentiates heat-dependent transmission through every affected row, refits bounded weights, projects cumulative packet balances down the observation tree, then searches integer rounding errors through a triangular approximation. Same-node transfers and gate changes are rescored with full downstream attenuation. Tight dose or heat reserves trigger additional fits. The algorithm reads only case inputs and unit columns.','',
'The upgraded six-start baseline uses the same nonlinear derivative and cumulative charge constraints. It balances integer quotas by least rounding error and repairs gate and range choices with exact nonlinear ranking after each sweep. It passes all integration, calibration, transport, charge and safety checks. Its remaining failures are motion dispersion. The decoupled control fits one third of the prescription independently at each observation. The standalone Gaussian gives identical policy hashes on all twelve unmodified cases and fails only the calibrated instance-kernel intervention. The untouched workspace is the no-op control.','',
'## Docker results','',
'All runs used the requested Round 2 image on linux/arm64, two CPUs, four GiB, no network, no GPU and automatic removal. The launch environment pins all four requested thread variables to two. The verifier uses the documented single-thread BLAS setting in its workers. Each run has a log and JSON under results/r2. Run bash build.sh followed by bash validation.sh MODE from this directory to reproduce.','',
'| Mode | Reward | Checks | Accepted cases | Failed regimes | Seconds | Peak worker MiB |',
'| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
for name,d in data.items():
    counts=d['counts']
    rss=f'{runtime(d)[2]:.1f}' if plans(d) else '—'
    report.append(f"| {name} | {d['reward']:.1f} | {counts['pass']}/{counts['total']} | {sum(x['passed'] for x in cases(d))}/12 | {len(failed(d))} | {d['elapsed_sec']:.2f} | {rss} |")
report+=['',f"The strong baseline misses {status['strong_baseline_failed_cases']} cases across {status['strong_baseline_failed_regimes']} regimes. Its failing cases are "+', '.join(x['name'] for x in cases(data[wrong[1]]) if not x['passed'])+'. The no-op control produced no valid plans, so the verifier recorded a completeness failure in place of five score comparisons.','',
'## Binding limits','',
'Each cell gives pooled mean / maximum over the six regime maxima. Each regime separately enforces the same case ceiling. Headroom is 100 × (1 − value / ceiling).','',
'| Metric | Limits | Development | Reserve % | Fresh | Reserve % | Strong baseline |',
'| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
for key in keys:
    def pair(name,a='pooled',b='regime_max',fmt='.5f'):
        r=metrics(data[name])[key]
        return format(r[a],fmt)+' / '+format(r[b],fmt)
    def pct(name):return pair(name,'pooled_headroom_pct','regime_headroom_pct','.2f')
    report.append(' | '.join(['',key,pair('dev1','pooled_limit','regime_limit'),pair('dev1'),pct('dev1'),pair('fresh1'),pct('fresh1'),pair(wrong[1]),'']).strip())
report+=['','Worst safety endpoints are taken over every path and case. For lower bounds the reserve is 100 × (value / floor − 1).','',
'| Endpoint | Limit | Development | Reserve % | Fresh | Reserve % |',
'| --- | ---: | ---: | ---: | ---: | ---: |']
for i,(label,threshold) in enumerate(zip(['Target peak','Entrance peak','Distal peak','D95','V95'],['≤13.3','≤9.2','≤9.85','≥7.65','≥65'])):
    row=[label,threshold]
    for name in ['dev1','fresh1']:
        *_,x,m=limits(data[name])
        row.extend([f'{x[i]:.5f}',f'{m[i]:.2f}'])
    report.append('| '+' | '.join(row)+' |')
report+=['',f'The ten binding continuous checks (five pooled and five maxima) range from {min(heads):.2f}% to {max(heads):.2f}% headroom across both suites. Individual case diagnostics span {min(caseslack):.2f}% to {max(caseslack):.2f}%. Worst safety reserves span {min(safety):.2f}% to {max(safety):.2f}%. The verifier has {wall:.2f}× time reserve and the slowest planning worker has {worker:.2f}×. Maximum RSS was {peak:.2f} MiB.','',
'## Reproducibility and disclosure','',
'The first validation offset was 80345245. Both preliminary runs passed, but one distal RMS reserve was only 13.71%. The preliminary records remain in results/r2/preliminary. I added active-set retries for narrow reserves without changing thresholds or the generator. A second validation at offset 85482636 passed all checks and met the pooled and worst-case targets. An individual interim value had 28.55% slack. I added a balanced refit that accepts only an improvement to the largest normalized burden while retaining safety reserves. A third holdout at offset 26571122 passed with 14.45% target reserve and one interim value with 30.04% slack. I then expanded the exact thermal replay of alternate gates and paired changes and included the dose-volume endpoints in the balance check. All three earlier offsets are rerun as regression sets. All three regression suites pass and their pooled and worst-case reserves range from 15.79% to 19.91%. One nonbinding case in regression2 still has 28.55% interim headroom. Its paired case sets that regime’s interim maximum. The earlier results are retained in results/r2/second and results/r2/third. The final manifest was written before drawing the fresh seed offset '+str(status['validation_seed_offset'])+'. All twelve policy hashes differ between suites. Every policy hash, case endpoint, error and aggregate repeats exactly within its suite.','',
'The worker uses a lower triangular history matrix. The separate verifier advances scalar charge, heat and dose on each path. The analytic audit includes shared ancestry, simultaneous siblings, nonterminal peaks, zero pulses, temporary deficits, overflow before extraction and nonzero final inventory. The worker and scalar implementation also agree to 1e-12 Gy on 120 random policies. See upstream.log, check-contract.log and frozen.sha256. PUBLIC-HANDOFF.md contains only participant-visible information and public digests. The original MIT notice remains in tests/LICENSE.']
Path('A-REPORT.md').write_text('\n'.join(report)+'\n')
Path('A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
