from verify import *
def hr(d):
    return [100*(1-c['detail']['loss']/c['detail']['ceiling']) for c in d['cases'] if 'loss' in c['detail']]
def table(label):
    d=load(label,int(label in labels))
    losses=scores(d)
    count=sum(1 for c in d['cases'] if not c['passed'] and 'loss' in c['detail'])
    return '| '+label+' | '+str(d['reward'])+' | '+str(d['counts']['pass'])+' | '+(str(count)+' | '+' | '.join(f'{v:.7f}' for v in losses[-5:]) if losses else '— | — | — | — | — | —')+' |'
dev=hr(load('dev1',1))
fresh=hr(load('fresh1',1))
scopes=['Inversions','Translocation relay','Homolog cancellation','Circles','Multiple chromosomes','Mixed','Pooled']
rows=[]
for j,scope in enumerate(scopes):
    rows.append('| '+scope+' | '+' | '.join(f'{dev[i]:.2f} / {fresh[i]:.2f}' for i in range(5*j,5*j+5))+' |')
report=f"""# Role A verification for Round 2

**Ready for independent Role B review.** This is a single C++17 inference task in T05_CSB. The compbio-gpu ARM64 base runs with two CPUs and no GPU. The complete Round 1 B report was read before editing. B and C reports at this point describe Round 1. Their copies and prior A artifacts are preserved in r1/.

## Physical and computational changes

The oriented interval engine still walks alternating edges, classifies telomeres and centromeres, and represents short circles with parallel edges. The driver keeps the raw junction list local. The pin is abf15184551167449d3770e5d84dd2122c090fbc. See PROVENANCE.md for source mapping and extension boundaries.

A new fold is an internal gap in the traversed arm. Its fate depends on the selected daughter. A retained inverted suffix can duplicate older gaps in reverse order. A later break can return to a surviving fold and stabilize the retained derivative for the remaining cycle. The older strategy treated every later cut as a fixed fraction of the current length. The benchmark's healing rule and exact marker counts are synthetic extensions of the upstream cell cycle.

Pools count three genomic loci in A1 and the two late slots. Overlapping pools may probe two different positions on one bridge. They share one uncertain order with all noisy windows. Conservation of retained and reciprocal copies forces the reported means into agreement with every pool under a single implied swap probability. The grader also scores the complete histories, phase pairs and expected retained dosage fraction at every generation. Dividing by the replication budget 2^t gives all three divisions comparable scale. This is retrospective inference.

The oracle tracks oriented runs and fold offsets. It checks assignment support across shared probes and sample order, then jointly integrates noisy observations and exact constraints. It handles zero-probability separator states explicitly. As a resource guard the reference rejects elimination cliques above four million entries. No such rejection occurred in either suite. Arbitrary dense graphs beyond the tested layouts have no runtime guarantee.

## Replay and wrong controls

The three original source writes and three later edits recovered the 33,037-byte trial file in a-controls/r1_winner/. Its SHA-256 is 00fc8653200a067de9326ffacecaad3299c784c37ee52d2445a7be98bc4853cb. The archived Docker replay earned 1.0 on 45/45 and exactly reproduced all 35 recorded losses. The same unmodified translation unit built, returned valid rows in all six Round 2 panels and repeated byte-for-byte. It failed 31 of 35 loss limits including all five pooled limits, plus the boundary and six panel conservation checks.

The table gives passes out of 51 checks, failed continuous limits out of 35 and the five pooled losses. Each control used the same frozen Docker verifier as dev1.

| Run | Reward | Passed | Over limit | Bridge | Linear | Circle | Phase | Dosage |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(table(x) for x in ['dev1','fresh1']+controls)}

The strong control solves the full fold-aware noisy model exactly and uses its posterior marginals as inputs to a second exact solve for all pooled counts and the common order. This loses dependencies among paths, order and phase. It passed conservation, output validity and replay. It exceeded dosage limits in all six regimes and pooled, and the linear limit on homolog cancellation. The decoupled control uses full single-path evolution with other derivatives at baseline. The bypass computes priors from class and site metadata without reconstructing arms. The untouched starter returned no rows.

## Calibration and independent validation

The development calibration in runs/duplex used 9,000 calls per panel. freeze.py divided the recorded six-decimal losses by 0.805 per regime and 0.813 pooled, rounding ceilings to seven decimal places. The final verifier compares unrounded losses. frozen.sha256 was written before drawing the separate 64-bit seed in validation.seed. Only the generator seed differs between the two suites. The initial pilot serialization error and pre-freeze calibration runs used provisional checks and are excluded from the acceptance evidence.

Each entry gives **dev / fresh** percent headroom, computed as 100 × (1 − loss / ceiling). All 35 cells on both suites are within 15–24%. Each suite repeated with identical losses on all 54,000 scored calls in aggregate, with an additional byte-for-byte relay panel check in every run.

| Scope | Bridge | Linear | Circle | Phase pair | Dosage |
|---|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

The minimum time margin over candidate builds, all invocations and total verifier wall times was {min(ratios):.2f}×. The four measured runs are in validation.log. Each container used automatic removal, two CPUs, 4 GiB of memory, no network and all four thread caps at two. The private runner has a forced cleanup trap. The image was removed and no task containers remained after the final runs.

## Cross-checks and handoff

The Docker audit compared 370,389 exact marker counts and 2,804,868 dosage fields over 600 additional calls, including 642 paths shared between pools. All counts matched. Maximum dosage error was 2.23e−16 or less. Direct enumeration of 192 feasible joint assignments on a small two-pool genome agreed with oracle marginals to the same precision. The public smoke passed and checks shape and probability bounds only.

Run python3 verify.py here to check the archived replay, frozen digests, contract limits, repeated losses, both seed sets, time budgets and discrimination gates. PUBLIC-HANDOFF.md lists the ten public files. The filename and content scan passed. No upstream identity, author, personal account, mirror, host path, validation seed, control or reference solution is in the public workspace. Role B still needs an independent review.
"""
(root/'A-REPORT.md').write_text(report)
status=json.loads((root/'r1/A-STATUS.json').read_text())
status={k:v for k,v in status.items() if not k.startswith('r0_')}
status.update(round=2,status='ready_for_b',scored_calls_per_suite=54000,wrong_controls_failed=5,strong_baseline_failed_regimes=strong,r1_archived_reward=1.0,r1_winner_reward=0.0,r1_winner_failed_limits=31,control_rewards={k:0.0 for k in controls},binding_headroom_pct=[round(min(margins),5),round(max(margins),5)],max_individual_headroom_pct=round(max(margins),5),min_runtime_factor=round(min(ratios),3),checks=51,continuous_limits=35,oracle_dev_rewards=[1.0,1.0],oracle_fresh_rewards=[1.0,1.0])
status['real_system_mechanisms']+=['orientation-dependent fold inheritance, recurrent rupture and irreversible healing','overlapping exact probe counts linked to noisy libraries by reciprocal dosage and common sample order']
(root/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
