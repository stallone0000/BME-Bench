import json
from pathlib import Path
def read(p):
    return json.loads(Path(p+'/results.json').read_text())
o,s,h,b=map(read,['oracle','strong/logs/verifier','enhanced/logs/verifier','ablation/verifier'])
print("""# Blind verification • repair required

The submitted oracle scores zero. Its respiratory-step center error exceeds the public adverse limit. No public threshold, seed or workload was changed after freezing. The original tests were moved unopened into the private unread directory. See b-controls/frozen.sha256. No prior round archive was present.

## Public checks and method

All nine handoff hashes matched. No identifying paper, author, host, mirror or repository strings were found on the public surface. The generic license and corporate notices remain. Docker inherits root from the authorized imaging base. The contract and task explicitly select CPU and zero GPUs. The adapted attention, reference box transform, query propagation, affinity and single-direction identity loop execute in PyTorch. The input is a physical HU phantom with a simulated encoder. There was no scoring ambiguity requiring a change.

Each family uses eight independent 18-plane scans with five targets each, one through-going vessel, random obliquity, shared motion, correlated background, Gaussian edge spread, partial volume, spurious proposals, duplicates and interior dropout. The first five families are standard. The rest stress blur, contrast, step motion, vessel confusion, lateral contact, consecutive support and streaks with missing proposals. The generator uses a correlated quadratic form whose coordinate projections are the sampled half-widths. Matching uses greedy volume IoU with the specified strict threshold and ID ordering. Sums and observation counts are pooled before division. The two area limits depend on the competing loss. No additional accuracy cutoffs apply.

The main-container verifier starts with a zero reward, uses fresh temporary inputs and passes no truth to the isolated Python inference process. It hashes the protected source, checks fixed bindings, wraps callback inputs for mutation detection and checks final support, bounds and overlap. The core checks malformed heads, assignments and corrections. A parent monitors inference peak RSS and the 480 s deadline. This detects ordinary bypasses and is not a security sandbox against malicious root code. Crash and structural failures mark all 96 cases failed. Otherwise each case inherits its regime and pooled gates.

## Harbor 0.28.0

| Agent | Reward | Pass / fail | Exceptions | Verifier s | Inference s | Peak KiB |
|---|---:|---:|---:|---:|---:|---:|""")
for name,d,sec in [('oracle',o,10.491677),('nop',read('nop'),3.925340)]:
    print(f"| {name} | 0.0 | {d['counts']['pass']} / {d['counts']['fail']} | 0 | {sec} | {d['inference_sec']:.6f} | {d['peak_kib']} |")
print("""
The 600 s timeout exceeds four times the oracle duration (41.966708 s). The 3 GiB process limit and 480 s inference limit both have over 80% spare capacity. All raw results are retained in b-controls. Run native.sh for the native pair and run.sh for the three additional mandatory controls, then enhanced.sh and ablation.sh separately.

## Discrimination

| Control | Reward | Pass / fail | Finding |
|---|---:|---:|---|
| nop | 0.0 | 0 / 96 | All 480 targets missed, empty denominators |
| standalone-bypass | 0.0 | 0 / 96 | Compiled connected-component driver rejected by prefix hash |
| static | 0.0 | 0 / 96 | Unrefined anchors with association exceeded 48 live queries |
| strong | 0.0 | 0 / 96 | 11 of 12 regimes pass. Axial neighbors fail both area ceilings and miss rate. Pooled missed area fails |""")
print(f"| Strong with taper | {int(h['counts']['pass']==96)}.0 | {h['counts']['pass']} / {h['counts']['fail']} | {', '.join(k for k,v in h['families'].items() if not v['passed']) or 'All gates pass'} |")
print("""
Strong uses robust Gauss–Newton fitting of a blurred oriented ellipse and local background plane, duplicate suppression, Hungarian assignment with size and affinity costs, and support-length rejection. It merges consecutive nodes and rejects the long result. The extra control closes tracks when the latest mean width drops below 84% of its maximum and 91% of the previous width after at least three observations.

## Motion counterexample

Reproduce with phantom.make(7, k) for k from 0 to 7, using seed components [735192, 7, k]. The shared sinusoidal translation gains an additional (2.9, −1.885) pixels on slabs 5 through 9. The center cap with 15% reserve is 0.1632 mm. The table shows center error sums in mm and observation counts. Individual scans have no independent accuracy threshold.

| k | Oracle sum | Common | Raw center sum | Common |
|---|---:|---:|---:|---:|""")
for i in range(56,64):
    print('|',i-56,'|',*sum(([v,'|'] for d in (o,b) for v in d['cases'][i]['observations'][2]),[]))
print("""
In a private diagnostic run, replacing only the final smoothed center with the measured center passed 96/96, reward 1.0. This isolates the failure to finalization. Large shared displacements can receive small weights from the initial zero-shift estimate. Preserve reliable measured centers or robustly initialize common motion before downweighting. Recheck accuracy and discrimination together. The diagnostic run does not qualify as the submitted oracle.

## Observed values and ceilings

Each cell gives measured value / applicable ceiling. Headroom is 100 × (1 − value / ceiling) for the submitted oracle. Center, diameter and change are in mm. Other rows are fractions. Negative conditional ceilings mean the other area loss already precludes passing.

| Regime | Metric | Oracle | Reserve % | Strong | Strong with taper | Raw-center oracle |
|---|---|---:|---:|---:|---:|---:|""")
for k,v in o['families'].items():
    for key,x in v['values'].items():
        def cell(d):
            r=d['families'][k]
            return f"{r['values'][key]} / {r['limits'][key]}"
        print(f"| {k} | {key} | {cell(o)} | {100*(1-x/v['limits'][key]):.4f} | {cell(s)} | {cell(h)} | {cell(b)} |")
