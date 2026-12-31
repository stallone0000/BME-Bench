"""Verify the frozen evidence and write the private handoff."""
from pathlib import Path
from hashlib import sha256
import json, re, statistics as st, subprocess
a=Path(__file__).resolve().parent
task=a.parents[1]/'tasks'/a.name
e=a/'evidence/r2'
for manifest,base in [('freeze',task),('controls',a)]:
    for line in (e/(manifest+'.sha256')).read_text().splitlines():
        digest,path=line.split()
        assert sha256((base/path).read_bytes()).hexdigest()==digest,path
subprocess.run(['python3',str(e/'verify_replay.py')],check=True)
assert (e/'physics.log').read_text().count('scores OK')==6
controls=['r1_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop']
runs=['dev-1','dev-2','fresh-1','fresh-2']
D={}
wall={}
for label in runs+controls:
    path=e/label
    d=D[label]=json.loads((path/'results.json').read_text())
    assert d['reward']==float((path/'reward.txt').read_text())==float(label in runs)
    m=re.search(r'real\s+(\d+)m([\d.]+)s',(path/'run.log').read_text())
    wall[label]=60*int(m[1])+float(m[2])
    assert d['counts']['total']==234 and d['memory']['passed']
    assert d['ceilings']==D['dev-1']['ceilings']
    if label in controls[3:]:
        assert any('NotImplementedError' in c.get('detail','') for c in d['cases'])
        continue
    assert d['determinism']['passed'] and all(c['passed'] for c in d['cases'] if c['family']!='ceilings')
    for name,reg in d['regimes'].items():
        rows=[c['metrics'] for c in d['cases'] if c['family']==name]
        assert len(rows)==32
        for key,value in reg['means'].items():
            assert abs(st.mean(row[key] for row in rows)-value)<1e-12
    for key,value in d['pooled']['means'].items():
        assert abs(st.mean(r['means'][key] for r in d['regimes'].values())-value)<1e-12
for split in ['dev','fresh']:
    x,y=[D[split+'-'+i] for i in ['1','2']]
    assert x['cases']==y['cases'] and x['regimes']==y['regimes'] and x['pooled']==y['pooled']
assert D['dev-1']['pooled']!=D['fresh-1']['pooled']
runtime=600/max(wall[r] for r in runs)
def failed(label):
    return sum(not r['passed'] for r in D[label]['regimes'].values())
assert failed(controls[1])>=4 and failed(controls[0])>0
limits=D['dev-1']['ceilings']
keys=list(limits['pooled'])
margins=[]
cells=[]
tables=[]
for run in ['dev-1','fresh-1']:
    d=D[run]
    for family,r in [('pooled',d['pooled']),*d['regimes'].items()]:
        cap=limits['pooled'] if family=='pooled' else {k:v[int(family[1])] if isinstance(v,list) else v for k,v in limits['regime'].items()}
        values=r['means']
        margin=[100*(1-values[k]/cap[k]) for k in keys]
        if family=='pooled':
            margins.extend(margin)
            by_reg=[]
        else:
            by_reg.append(margin)
            cells.extend(margin)
        tables.append('| '+run+' | '+family+' | '+' | '.join(f'{values[k]:.6f} ({v:.2f}%)' for k,v in zip(keys,margin))+' |')
    margins.extend(map(min,zip(*by_reg)))
print('binding',min(margins),max(margins),'cells',min(cells),max(cells),'runtime',runtime)
assert all(D[r]['determinism']['max_abs_diff_v']==D[r]['determinism']['max_abs_diff_den']==0 for r in runs)
assert min(margins)>=15 and max(margins)<=24 and max(cells)<=28 and runtime>=4
rows=[line.split('|') for line in (task/'environment/CONTRACT.md').read_text().splitlines() if ' | 0.' in line]
assert len(rows)==5
for key,row in zip(keys,rows):
    assert float(row[3])==limits['pooled'][key]
    lim=limits['regime'][key]
    assert list(map(float,row[4].split(',')))==(lim if isinstance(lim,list) else [lim])
# Cross-check all earlier development suites against the final ceiling table.
seed_history=[]
for sub in ('first-freeze','second-freeze','.'):
    root=e/sub
    seed_history.append(int((root/'fresh.seed').read_text()))
    assert (root/'controls.sha256').read_bytes()==(e/'controls.sha256').read_bytes()
    def immutable(directory):
        return [x for x in (directory/'freeze.sha256').read_text().splitlines()
                if not x.endswith(('CONTRACT.md','verify_hidden.py'))]
    assert immutable(root)==immutable(e)
    for which in ['dev-1','fresh-1']:
        record=json.loads((root/which/'results.json').read_text())
        assert record['reward']==1
        if which=='dev-1':
            assert record['pooled']['means']==D['dev-1']['pooled']['means']
        for family,group in [('pooled',record['pooled']),*record['regimes'].items()]:
            for metric,v in group['means'].items():
                bound=limits['pooled' if family=='pooled' else 'regime'][metric]
                if isinstance(bound,list): bound=bound[int(family[1])]
                assert 15<=100*(1-v/bound)<=28,(sub,family,metric,v,bound)
assert len(set(seed_history))==3
out=[]
add=out.append
add("""# Round 2 Role A verification

## System and scope

The task remains a single conditional protein trajectory decoder on the upstream matcher. The solver implements one method, with no alternative submission interface. The immutable sampler generates the bridge from the corrupted encoder. Both estimated fields flow through the fixed drift step. An independent formula checks both the standardized residual and the update. The pinned Kabsch code defines the physical alignment. See PROVENANCE.md and the accompanying upstream notice for the source mapping. These are synthetic four-helix inverse problems. The scores have no experimental or clinical validation.

Each assembly switches twice in one helix and twice in a pair with opposite signed screw motions. The inactive ensemble covers three collective modes and excludes these states. A shared registration error may now have both the displacement and spin of a real event. Direct readout subtraction mixes these errors with differential calibration. Common symmetric strain and an additional affine map with rotation and translation have independent change points. Gap placement preserves observations across switch boundaries. The six regimes stress mixed measurements, frequent common recalibration, screw-like misregistration, low interpolation times with outliers, long occlusion with stronger collective motion, and changing kinetics with frequent differential recalibration.

The reference solution jointly refines the detector transforms, per-record pose, collective motion and excited states. It combines robust relative affine fits and segmented strain estimates with a curved resting chart, temporally regularized least squares and a 21-state transition model. Within-transition contrasts help distinguish real switch boundaries from a persistent erroneous rigid transform. Dwell evidence is bounded and each participating helix has a separate amplitude estimate. The final reconstruction uses proper rigid copies with steric repair. No hidden constants, regime IDs or generator data enter the fit.

Each suite contains 192 independent assemblies, 27,648 transitions and a repeat after 191 intervening calls. The 384-case development pilot exceeded the 150-second runtime target on this shared host. The frozen suite retains six regimes with 32 assemblies each. Early pilots in evidence/r2 are excluded from the acceptance results. The initial holdout passed but gave only 13.83% pooled and 13.78% worst-regime gap margin. It is preserved in first-freeze as development evidence. Only the two gap limits changed from 0.291 and 0.303 to 0.298 and 0.310 Å. The second holdout also passed, but gave a 28.41% nonbinding fast-motion margin in R1. The final R1 fast ceiling was reduced from 0.330 to 0.326 Å before drawing another independent validation seed. See second-freeze for the complete previous oracle runs. The oracle, simulator, metrics and all control code stayed fixed. As a separate retrospective check, the report script applies the final limits to both earlier calibration sets as well. Every individual margin on those sets falls within 15–28%. The fast subset is the upper 64 of 568 lagged chain motions. Excessive smoothing misses rapid switches while spurious switching raises quiet-motion error. Absolute frame accuracy tests calibration and pose. Contact distances use the union of true and predicted contacts so expanding the assembly cannot remove the penalty for breaking true contacts. Transverse errors on missing chains test transfer from observed chains. Every prediction must satisfy chirality, rigidity, bond length, steric and field constraints.

## Mechanical replay and controls

The archived winning edits were reconstructed in order from the original agent trajectory. The replay on the archived verifier reproduced the original 1.0, including identical case records, regime scores, pooled scores and repeat. See a-controls/r1_winner, round1/edit*.sh and evidence/r2/verify_replay.py. Both versions accept the same method and argument shapes. No adaptation of the winner was needed.

The strong baseline fits both detector histories, the nonlinear ensemble chart, a temporal trajectory, consensus poses, shared offsets and a 21-state paired/single screw model. It infers dwell probabilities from profiled state fits to both observations. The static control registers each reference to observed bridge sites. The standalone control executes a reconstruction CLI on the example and leaves the required method unimplemented. The nop leaves the workspace unchanged. The last two fail at the interface, so they have no numerical means.

| Run | Reward | Valid assemblies | Failed regimes | Frame | Fast | Quiet | Contacts | Gaps | Wall s | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|""")
for name in controls+runs:
    d=D[name]
    scores=d['pooled']['means']
    count=sum(r['geometry_pass'] for r in d['regimes'].values())
    vals=' | '.join(f'{scores[k]:.6f}' if scores else '—' for k in keys)
    add(f"| {name} | {d['reward']:.1f} | {count} | {failed(name) if count else '—'} | {vals} | {wall[name]:.3f} | {d['memory']['peak_mib']:.2f} |")
add("""
## Oracle margins

Errors are in Å. Each parenthesis shows 100 × (1 − mean / applicable ceiling). The binding regime margin on each axis is the smallest across the six rows. The public contract lists all ceiling values and the regime order for the speed-dependent limits.

| Suite | Group | Frame | Fast | Quiet | Contact distance | Chain gaps |
|---|---|---:|---:|---:|---:|---:|""")
out.extend(tables)
add(f"""
Binding margins range from {min(margins):.2f}% to {max(margins):.2f}%. All individual regime margins range from {min(cells):.2f}% to {max(cells):.2f}%. The slowest full verifier took {max(wall[r] for r in runs):.3f} seconds against 600 seconds, giving {runtime:.2f}× headroom. Each seed reproduced all case records, including the repeated fields check, in two separate containers. The fresh suite differs from development only in the master seed.

## Reproduction

Run ./validate from this directory to check the hashes, rebuild offline, run physics checks, replay the archived winner, execute all five controls and both oracle repeats per seed, regenerate this report and remove the temporary image. The run and physics scripts set the four thread caps to two and limit containers to two CPUs and 4 GiB. The verifier independently caps process RSS at 3072 MiB. The evidence/r2 directory contains SHA-256 manifests, build log, seed, physics checks and per-run raw logs and JSON. The physics checks compare explicit independent reductions for every metric and reject reflected chains. The public snapshot and upstream source match are checked by audit.py. No hidden generation code or test datasets appear in the workspace. Role B and C reports in the parent authoring directory are historical Round 1 reviews.
""")
status=json.loads((a/'round1/A-STATUS.json').read_text())
del status['r0_winner_failed_regimes']
status.update(status="ready_for_b",round=2,wrong_controls_failed=len(controls),strong_baseline_failed_regimes=failed(controls[1]),
    r1_winner_failed_regimes=failed(controls[0]),r1_replay_reward=1.0,oracle_rewards={r:D[r]['reward'] for r in runs},
    control_rewards={r:D[r]['reward'] for r in controls},min_headroom_pct=round(min(margins),3),
    max_headroom_pct=round(max(margins),3),max_regime_cell_headroom_pct=round(max(cells),3),
    runtime_headroom=round(runtime,3),cases_per_regime=32,evidence='evidence/r2')
status['real_system_mechanisms'][-2:]=['Concerted counter-screw switching versus rotating registration errors','Independent blockwise strain and affine readout misregistration','Proper rigid chain conservation and contact-distance fidelity']
(a/'A-REPORT.md').write_text('\n'.join(out))
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
