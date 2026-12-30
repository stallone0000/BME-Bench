from check_results import *
import hashlib
verify()
a=r.parent
t=a.parents[1]/'tasks'/a.name
fresh=int((r/'validation.seed').read_text())
results=[load(name) for name in runs]
lo=min(x['headroom_pct'] for name in runs for x in locks(name))
hi=max(x['headroom_pct'] for name in runs for x in locks(name))
assert 15 <= lo <= hi <= 24
slow=max(timing(name)[0] for name in runs)
strong=control_names[1]
failed=[x['family'] for x in physical(strong) if not load(strong)['families'][x['family']]['passed']]
def table(names,vals):
    return '\n'.join(['| '+' | '.join(names)+' |','|'+'|'.join(['---']+['---:']*(len(names)-1))+'|']+['| '+' | '.join(map(str,line))+' |' for line in vals])
def metrics(name):
    rows=[]
    for f in [p['family'] for p in physical(name)]+['pooled']:
        row=[f]
        for item in locks(name):
            if item['family']==f:
                row.append(f"{item['value']:.7f} ({item['headroom_pct']:.2f}%)")
        rows.append(row)
    return table(['Group','Commission','Delay µs','Log tx','Field','Half-max','Exposure'],rows)
times=[]
for name in runs+control_names:
    sec,mem=timing(name)
    d=load(name)
    times.append([name,d['reward'],f"{d['counts']['pass']}/{d['counts']['total']}",f'{sec:.3f}',f'{mem:.2f}'])
peaks=[max(x['max_peak'] for x in physical(n)) for n in ('dev1','fresh1')]
report=(r/'overview.md').read_text()+f'''
## Final Docker matrix

The final suite ran in fresh network-disabled Linux ARM64 containers with two CPUs, 3072 MiB, no GPU, no swap expansion and --rm. Each test starts from the public build. Setup and tests are staged behind /root and copied into private directories. The candidate runs as uid and gid 65534 with no supplementary groups. Wall times include test.sh and interpreter startup. Memory is cgroup memory.peak for the whole container.

{table(['Run','Reward','Checks','Seconds','MiB'],times)}

Worst oracle wall time was {slow:.3f} s. This leaves {600/slow:.2f}× against the 600 s budget and {540/slow:.2f}× against the internal deadline. Smoke also passed as uid 65534. Each oracle run passed all 66 checks. Repeated runs reproduced the entire check list including all numerical values and replay checks, with no rounding before comparisons.

## Calibration and independent validation

Development root 582370146 and pilot root 3760218849 informed the initial limits. A first holdout at 155942552550846 passed twice but had a low 11.64% memory-regime exposure margin and a high 26.38% shadow exposure margin. That suite became calibration data. The revised limits adjust oblique transmission and four exposure ceilings. The scoring implementation, phantom generation and oracle stayed fixed. After verifying exact equality of all public and private thresholds, a new independent root {fresh} was drawn. Only the private root seed changes on validation. No phantom selection, trial selection or randomized restart at grading time.

Headroom is 100 × (1 − loss / ceiling). All 42 limits per suite are included below. Margins range from {lo:.2f}% to {hi:.2f}%. The maximum pointwise relative peak errors across the development and validation suites were {peaks[0]:.6f} and {peaks[1]:.6f} against the 0.12 guard.

### Development

{metrics('dev1')}

### Independent validation

{metrics('fresh1')}

## Control evidence

All five final controls pass static integrity. Only the untouched nop stops at a missing method. The private receipts record each failure. The early exit rule stops if all three opening sessions of a regime violate a mandatory physical check.

* r0_winner uses the recovered solver unchanged as described above.
* decoupled_or_static implements the full commissioning inverse once and keeps the result fixed. It completed three sessions with a maximum peak error of {physical('decoupled_or_static')[0]['max_peak']:.6f}. A preliminary packaging error in this control was fixed before scoring it.
* standalone_bypass substitutes an analytical CT plate attenuation model for the learned envelope. It uses the same tracker and compound synthesis. It fails the independent complex kernel and pressure checks.
* nop leaves the starter untouched and raises NotImplementedError in frames.
* strong_competent_baseline uses the same initial inverse, drift model, detector, shock comparison, exact clock and corruption search, continuous load prior and nonlinear fit. It conditions on the previous endpoint as fixed. The reference updates that endpoint jointly with the innovation and propagates the posterior covariance. The baseline completed every session and failed {len(failed)}/6 regimes. Negative percentages below are ceiling violations.

{metrics(strong)}

## Reproduction and handoff

Use r1/build.sh, r1/final.sh, r1/check_results.py and r1/audit.py from this authoring directory, then remove the temporary build with docker rmi -f bmebench-a-bme-168-miccai-tfusoperator-operator-learn:r1. Each private r1/<run>.json contains the full check records, and the matching log contains shell timing, reward and memory. r1/archived.json and r1/recovery.log document the positive Round 0 control. r1/preliminary contains the earlier holdout. The audit compares the public artifact hashes, frozen source, license, prefix offsets, public and private limits and anonymity scan. PUBLIC-HANDOFF.md contains only public information. The previous B and C reports describe Round 0. This is Role A Docker verification pending independent Round 1 review.
'''
(a/'A-REPORT.md').write_text(report)
status=dict(status='ready_for_b',round=1,task_id=a.name,subdomain='T10_TDST',stack='physics-robotics',platform='linux/arm64',gpu_required=False,
           commit_sha='a51acc7c6f0e2626703f02bf4137d1ce3daa30f2',repo_url='https://github.com/cmme-lab/tfusoperator',
           sessions=432,epochs=9,regimes=6,continuous_checks=42,oracle_rewards={n:load(n)['reward'] for n in runs},
           dev_seed=582370146,validation_seed=fresh,headroom_pct=[round(lo,4),round(hi,4)],slowest_wall_seconds=slow,
           runtime_factor=round(600/slow,3),wrong_controls_failed=5,strong_baseline_failed_regimes=len(failed),
           controls={n:load(n)['reward'] for n in control_names},r0_reproduction=load('archived')['reward'],
           real_system_mechanisms=['Frozen dual-volume conditioned neural operator','Multiband coherent array calibration','Causal load and creep tracking with detector memory','Committed squared-pressure exposure maps'],
           evidence='r1/',contract_sha256=hashlib.sha256((t/'environment/CONTRACT.md').read_bytes()).hexdigest())
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
