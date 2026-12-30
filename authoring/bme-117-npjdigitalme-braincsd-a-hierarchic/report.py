"""Require the complete proof before publishing the round-one handoff status."""
import hashlib, json, math, re, subprocess
from pathlib import Path

a=Path(__file__).resolve().parent
root=a.parents[1]
t=root/'tasks'/a.name
r=a/'results'
seed=json.loads((a/'seed_spec.json').read_text())
hashfile=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
subprocess.run(['sha256sum','-c',str(a/'r1-freeze.sha256')],cwd=t,check=True)
p=next((root/'synth/harbor-jobs/bme-sol-bme-117-npjdigitalme-bra-r0-a1-1798575201').glob('*/verifier/results.json'))
archive=a/'r0-record/replay.json'
assert archive.read_bytes()==p.read_bytes() and json.loads(archive.read_text())['counts']['pass']==102
assert (r/'oracle1.json').read_bytes()==(r/'oracle2.json').read_bytes()
axes='Retained Censored Run Windows Change Cohort'.split()
limits={k:list(map(float,vals)) for k,*vals in (line.split() for line in (t/'tests/limits.txt').read_text().splitlines())}
controls=['r0_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop','single_pattern','fixed_transit']
modes=controls+['oracle1','oracle2']
def rms(xs):
    xs=list(xs)
    return math.sqrt(math.fsum(x*x for x in xs)/len(xs))
stats={}
data={}
for name in modes:
    d=json.loads((r/(name+'.json')).read_text())
    trace=(r/(name+'.stderr')).read_text()
    vals=dict(re.findall(r'^(\w+)=([0-9.]+)$',trace,re.M))
    case=d['cases']
    score=float(vals['reward'])
    assert score==float(name.startswith('oracle')) and len(case)==102
    assert d['counts']['pass']==sum(c['passed'] for c in case)
    s=stats[name]=dict(reward=score,passed=d['counts']['pass'],seconds=int(vals['elapsed_ms'])/1000,peak_bytes=int(vals['peak_bytes']))
    assert s['peak_bytes']<=3*1024**3 and s['seconds']<570
    if name in ('standalone_bypass','nop'):
        assert 'mask.view' in trace and s['passed']==0
        continue
    assert 'Interface OK' in trace and all(c['passed'] for c in case[:24])
    errors=[c['errors'] for c in case[:24]]
    rows=data[name]={}
    fails={}
    for j,key in enumerate(limits):
        cells=case[24+6*j:30+6*j]
        assert [c['axis'] for c in cells]==axes
        rows[key]=[c['error'] for c in cells]
        for k,c in enumerate(cells):
            selection=errors if key=='Pooled' else errors[2*j:2*j+2]
            assert abs(c['error']-rms(x[k] for x in selection))<1e-12
            assert c['family']==key and c['limit']==limits[key][k]
            assert c['passed']==(c['error']<=c['limit'])
        fails[key]=sum(not c['passed'] for c in cells)
    s.update(failed_regimes=sum(bool(x) for x in list(fails.values())[:-1]),pooled_failures=fails['Pooled'])
    assert s['failed_regimes']==(0 if score else 12)
    assert s['pooled_failures']==(0 if score else 5 if name in ('strong_competent_baseline','fixed_transit') else 6)
    if name=='strong_competent_baseline':
        assert all(n==5 for n in fails.values())
        assert all(rows[k][-1]<=limits[k][-1] for k in limits)
    if score:
        assert s['seconds']<=570/4 and s['passed']==102

ref=data['oracle1']
head={k:[100*(1-x/y) for x,y in zip(ref[k],limits[k])] for k in limits}
margins=sum(head.values(),[])
assert min(margins)>=15 and max(margins)<=24
for k,pool in enumerate(limits['Pooled']):
    assert pool<rms(row[k] for row in list(limits.values())[:-1])
    assert all(row[k]<pool*math.sqrt(12) for row in list(limits.values())[:-1])
timing=max(stats[k]['seconds'] for k in modes[-2:])
diag=[list(map(float,line.split())) for line in (r/'adjoint.log').read_text().splitlines()]
assert len(diag)==12
checks=[max(row[j] for row in diag) for j in (1,2,3)]
assert checks[0]<1e-10 and checks[1]<1e-7 and checks[2]<1e-10
def table(header,rows):
    return '\n'.join('| '+' | '.join(map(str,row))+' |' for row in [header,['---']*len(header),*rows])
def grid(values,fmt):
    return table(['Regime',*axes],[[k,*[format(x,fmt) for x in row]] for k,row in values.items()])
performance=table(['Run','Reward','Pass / 102','Failed regimes','Pooled failures','Seconds','Peak MiB'],[
    [name,s['reward'],s['passed'],s.get('failed_regimes','—'),s.get('pooled_failures','—'),f"{s['seconds']:.3f}",f"{s['peak_bytes']/2**20:.1f}"] for name,s in stats.items()])
pooled=table(['Method',*axes],[[k,*[f'{x:.6f}' for x in data[k]['Pooled']]] for k in [*controls[:3],*controls[-2:],'oracle1']]+[['Ceiling',*limits['Pooled']]])
physical=[float(row.split()[1]) for row in (r/'physics.log').read_text().splitlines()]
assert len(physical)==24 and max(physical)<1e-10
assert all(ref[k]==[c['error'] for c in json.loads((a/'pilot/r1.log').read_text().splitlines()[-1])['cases'] if c['family']==k] for k in ref)

prior=root/'easy-pool'/(a.name+'__round-0')/'tests/limits.txt'
previous={k:list(map(float,xs)) for k,*xs in (line.split() for line in prior.read_text().splitlines())}
def old_fails(key):
    return sum(x>y for x,y in zip(data['r0_winner'][key],previous[key]))
assert old_fails('Pooled')>0
manifest=''.join(hashfile(path)+'  '+str(path.relative_to(a))+'\n' for group in [a/'a-controls',r] for path in sorted(group.rglob('*')) if path.is_file())
(a/'evidence.sha256').write_text(manifest)
report=f"""# Role A · Round 1 engineering report

## Outcome

Two fresh ARM64 Docker runs earned **1.0**. Each passed 24 acquisition and output checks, the mandatory exact replay and all 78 numerical limits. The recovered Round 0 submission earned **0.0** after passing the interface and all 24 integrity checks. It missed every pooled limit and failed all 12 regimes. The upgraded baseline failed five numerical axes per regime while meeting all cohort ceilings. All seven negative controls earned **0.0**.

## Source and physical model

The task remains fMRI-only atlas extraction and connectome synthesis. See PROVENANCE.md for the paper and pinned repository. The locked temporal/check and network routers match the upstream forward methods by Python AST. The acquisition interface and both starter modules retain the archived bytes. Echo slope, polarity cancellation and network calibration execute at the full 200 positions and 160 parcels. The worker verifies both scanner digests and traces extraction, both temporal correlation calls and refinement. The parent independently checks the calibrated masked signal to absolute error below 1e-10.

The simulated network sizes follow the six original intra-network banks. The phantom uses permuted memberships and synthetic processes. These results concern the inverse problem only. No patient scans, diagnosis, learned weights or downstream clinical performance are claimed.

* Unknown slice-packet displacement redistributes volume between neighboring contributions, preserving nonnegative weights and unit total. Motion increments drive a decaying history state even when a complete frame is censored. The packet shares the disturbance across rows with different sensitivities.
* Unknown parcel transit precedes slice timing. The two sampled interpolations do not collapse to a single shift. A motion-dependent mixture acts on these delayed sources before readout nuisance, spikes and censoring.
* Two hidden, distinct spatial modes contribute in different proportions to each network. Event amplitudes carry into subsequent blocks. Overlapping temporal tails cross windows. Cohort FC pools 24 independent repeats with the same recruitment schedule. Each run is centered within each reported time range. Subject FC is specific to the individual realization.
* All frames in a scan are available offline. A mandatory response-space check excludes time courses inconsistent with the common-grid profiles. The numerical bottlenecks include the two-core and 3 GiB limits. The hidden conditions separately stress motion, long gaps, thermal noise, slow recovery, through-plane disturbance, event memory, sparse retention, weaker coupling, impulses, transit spread, overlap and combined stress. Each has two fresh scans.

## Reference and controls

The reference expands the event recurrence into network-dependent innovation profiles. A matrix-free robust Gauss–Newton system couples the amplitudes, nuisance coefficients, transit times and displacement trajectories. Its derivatives include both the spatial transfer and the full packet relaxation history. Block-preconditioned conjugate gradients solve the linearized updates. Burst likelihoods on dominant networks identify the ordered covariance pair, with a penalty for uncertain amplitudes. The refinement propagates profile overlaps across networks after range-specific centering and uses an approximate posterior power correction for the subject. This is a deterministic estimator with finite iterations. It has no access to hidden draws or labels.

On the first scan of every regime, maximum relative adjoint discrepancy was {checks[0]:.3g} and relative directional finite-difference error was {checks[1]:.3g}. A separate forward impulse recurrence yielded a maximum absolute discrepancy of {checks[2]:.3g} for the normalized cohort moments. See results/adjoint.log. A literal time-domain simulation on fresh latent states for each of the 24 scans matched the reference forward operator to maximum error {max(physical):.3g}. It also checked volume conservation at both displacement extrema, covariance positivity and network counts. See results/physics.log.

The archived submission was reconstructed by replaying the three file writes and four patch steps recorded in the successful session. The helper recover_winner.py processes only those source edits. The installation script copies the recovered Python files verbatim. The archival Docker replay passed **102/102**, reward **1.0**, and r0-record/replay.json is byte-identical to the original Harbor results.json (SHA-256 `{hashfile(archive)}`). The same submission then used the unchanged interface on Round 1. Its dense posterior inference uses nominal mixing, the single known slice offset and a single pattern per block. These assumptions leave persistent artifacts and incorrect repeat covariance. It fails by measured errors under the published criteria. Even substituting the original, looser Round 0 limits on these new measurements would leave {old_fails('Pooled')} of 6 pooled errors over the limit and {sum(old_fails(k)>0 for k in previous if k!='Pooled')} of 12 regimes failing. This counterfactual uses the same six error definitions.

The upgraded baseline estimates each trajectory from robust packet projections with the full history operator and displacement prior. It propagates uncertainty into noise weights and then fits transit, paired routing, recurrent responses, mixed rows, nuisance and FC conditional on those trajectories. Freezing the first calibration still permits accurate cohort identification while losing individual fidelity. The static control performs masked weighted parcel ridge with network fallback and static covariance shrinkage. Two extra ablations retain the joint reference except for using one fitted pattern per block or fixing transit to its prior mean. The standalone script computes and saves a separate regression result. Its file cannot replace the required model calls. Both that control and the untouched starter fail at the legacy atlas mask interface. Dashes mark unscored numerical tests.

{performance}

## Acceptance and reproducibility

{pooled}

All thresholds were frozen before negative-control scoring from the full-precision pilot (pilot/r1.log and calibrate.py). Divide the per-regime RMS by 0.79 or pooled RMS by 0.83, then round the limit to four decimal places. No rounding applies to errors. The pooled bound on each axis lies strictly below the RMS of its 12 regime ceilings. Every regime ceiling also lies below √12 times the pooled bound. Either constraint can independently reject a candidate. The dual locks require all six metrics on both levels.

Headroom is 100 × (1 − error / limit). The observed range is **{min(margins):.3f}% to {max(margins):.3f}%**. The two reference results files have identical SHA-256 `{hashfile(r/'oracle1.json')}`. The slowest reference verification took {timing:.3f} s, leaving **{570/timing:.2f}×** against the 570 s internal limit and {600/timing:.2f}× against the 600 s outer timeout. Times exclude installation and smoke. Logs include container cgroup memory peaks. Docker used a 3 GiB hard memory and swap total, two CPUs, no network and no GPU. The archived solver's Round 1 replay used performance-core affinity during part of the run with the same two-CPU quota. The image ID and platform are in build.log.

The parent scorer holds all clean draws and transmits only acquisition and scan arrays to its worker. This assumes compliant submissions in the shared container. It does not sandbox hostile root code. The verifier samples anonymous plus shared memory at 0.2 s intervals and can miss short peaks. The solution and controls were checked in Docker, with no new Harbor solver trial. The miniature image example checks only the interface and finiteness.

Run archive-check.sh to repeat source recovery and the archived comparison. Run check.sh to build the Round 1 image and execute all controls and both reference runs. Run `validate.sh > results/adjoint.log` for the derivative checks and `physics.sh > results/physics.log` for independent time-domain checks. The audit.py script checks source identity, the task-wide anonymity scan and agreement of all published thresholds. The report.py script verifies the freeze, archived byte match, control failures, independent RMS calculations, numerical headroom and timing before emitting status. The public handoff lists the nine solver-facing files. r1-freeze.sha256 covers the entire task. evidence.sha256 covers the private controls and receipts. Earlier B/C receipts apply to Round 0.

## Reference headroom in percent

{grid(head,'.3f')}

## Exact submission replay errors on Round 1

{grid(data['r0_winner'],'.6f')}

## Strong baseline errors

{grid(data['strong_competent_baseline'],'.6f')}

## Reference errors

{grid(ref,'.6f')}
"""
(a/'A-REPORT.md').write_text(report)
status=dict(status='ready_for_b',round=1,task_id=a.name,subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,
            repo_url=seed['repo_url'],commit_sha=seed['head_sha'],platform='linux/arm64',
            real_system_mechanisms=['sparse temporal and network calibration','packet motion, volume transfer and spin-history coupling','transit delay and slice timing','paired network recruitment with inter-event carry','individual and repeat functional connectivity'],
            wrong_controls_failed=len(controls),strong_baseline_failed_regimes=stats['strong_competent_baseline']['failed_regimes'],
            archived_replay_identical=True,oracle_results_identical=True,metric_count=len(margins),
            headroom_percent=[min(margins),max(margins)],runtime_factor=570/timing,runs=stats)
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
print(performance)
