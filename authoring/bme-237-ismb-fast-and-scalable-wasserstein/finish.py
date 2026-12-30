from receipts import A,T,L,read,names,caps,labels
import json
import hashlib
import re

runs=['dev1','dev2','fresh1','fresh2']
controls=['r0_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop','r0_guarded']
res={k:read(k) for k in runs+controls}
for k in runs:
    rec=res[k]
    assert rec['reward']==1 and rec['seconds']<=150 and rec['ms']<=180000
    assert all(15<=x<=24 for x in rec['margin'][-1])
    assert all(15<=min(v)<=24 and max(v)<28 for v in zip(*rec['margin'][:-1]))
for k in ('dev','fresh'):
    assert res[k+'1']['rows']==res[k+'2']['rows']
    lines=lambda path:[line.split(' invalid')[0] for line in (L/(path+'.log')).read_text().splitlines() if line.startswith('plate ')]
    assert lines(k+'1')==lines(k+'2')
assert res['fresh1']['seed']==int((L/'validation-root.txt').read_text())
assert res['dev1']['seed']!=res['fresh1']['seed']
assert all(res[k]['reward']==0 for k in controls)
strong=res[controls[1]]
nreg=sum(len(m)>=2 for m in strong['misses'][:-1])
assert nreg>=4
assert (L/'smoke.log').read_text().count('interface OK')==2
assert '80 truth epochs zero' in (L/'audit.log').read_text()
for line in (L/'task.sha256').read_text().splitlines():
    sha,name=line.split('  ')
    assert hashlib.sha256((T/name).read_bytes()).hexdigest()==sha
out=[(A/'report-intro.md').read_text()]
def table(keys,rows):
    out.extend(['','|'+'|'.join(keys)+'|','|'+'|'.join(['---']+['---:']*(len(keys)-1))+'|'])
    out.extend('|'+'|'.join(map(str,row))+'|' for row in rows)
    out.append('')
out.append('## Docker receipts')
out.append('The exact tag is bmebench-a-'+A.name+':r1. Run check.sh from this directory with a run name as its first argument after building environment/. Pass 1182603287 as the second argument for fresh runs. Development roots are 634593–634595. Fresh roots are 1182603287–1182603289. Each is combined with a zero-based regime index. Both suites reproduced all 144 plate-level numbers and all 54 aggregate numbers exactly on the second run. Logs are in logs-r1. The private receipts.py recomputes the aggregation from the plate records and checks agreement with the contract. All 62 checks passed on each oracle run.')
table(['Run','Reward','Full seconds','Peak cgroup MiB','720 s factor'],[[k,r['reward'],f"{r['ms']/1000:.3f}",f"{r['mib']:.1f}",f"{720000/r['ms']:.2f}×"] for k,r in res.items()])
out.append('All manual runs used automatic removal, a cleanup trap, two CPUs, all four requested thread caps at two, no network and a 3 GiB cgroup limit without swap. The smallest stream factor at 600 s was %.2f×. Timing includes generation and scoring. The 720 s factor uses the entire test script wall time.'%min(600/res[k]['seconds'] for k in runs))
out.append('\n## Oracle accuracy')
table(['Metric','Pool limit','Dev','Dev margin','Fresh','Fresh margin','Tightest dev','Tightest fresh'],[[name,f'{caps[-1][i]:.5f}']+sum([[f"{res[k]['rows'][-1][i]:.8f}",f"{res[k]['margin'][-1][i]:.2f}%"] for k in runs[::2]],[])+[f"{min(m[i] for m in res[k]['margin'][:-1]):.2f}%" for k in runs[::2]] for i,name in enumerate(names)])
for k in runs[::2]:
    out.append('### '+('Development' if k=='dev1' else 'Fresh validation')+' errors and margins')
    table(['Condition']+names,[[lab]+[f'{x:.7f} ({v:.2f}%)' for x,v in zip(row,m)] for lab,row,m in zip(labels,res[k]['rows'],res[k]['margin'])])
out.append('Every pooled and tightest regime margin is in the requested 15–24% band. One nonbinding comparison, Local on the fresh high-residue plates, has 24.22% margin. The same metric binds at 16.23% on the resistant fast plates. No comparison exceeds 28%. The ceilings remain as frozen before validation.')
out.append('''
## Negative controls

* r0_winner preserves the final code reconstructed from the winning trajectory. See a-controls/r0_winner/README.md for replay and hashes. It consumed the unchanged field interface. On the first plate it exceeded the reservoir on five submissions and regressed on four. Its Cell error was 0.240708. Even two subsequent perfect plates would leave this regime at 0.080236 against 0.02001. The same lower-bound test fails for all six errors. A Cholesky failure interrupted the second plate. No pooled results are imputed for this run.
* r0_guarded adds a least-squares fallback for a failed Cholesky solve, the three-unit cap and an irreversible maximum over time. It retains the winning static model and empirical prior fitting. This extra run tests the numerical strategy independently of hard violations.
* strong_competent_baseline inverts paired barcode mixing, propagates multinomial marginal variances and fits all four rank profiles with 28 coefficients per gate. It models both detectors, carry, drug exposure, relaxation, consumption, early reads and all received intervals with analytical derivatives. It uses up to 65 damped iterations per series and applies the full constraints. Independent weighted fits omit covariance induced by demultiplexing. It completed every packet with zero physical violations.
* decoupled_or_static demultiplexes the first detector, subtracts event carry and fits a saturating response to three well centroids over a midpoint and slope grid. It retains the greatest committed displacement.
* standalone_bypass installs the full reference outside the editable module with a separate executable. Staging ignores it. nop uses the unmodified zero starter.
''')
table(['Completed control']+names+['Regimes missed','With ≥2 misses'],[[k]+[f'{x:.7f}' for x in res[k]['rows'][-1]]+[sum(bool(m) for m in res[k]['misses'][:-1]),sum(len(m)>=2 for m in res[k]['misses'][:-1])] for k in controls[1:]])
out.append('### Strong baseline by condition')
table(['Condition']+names+['Misses'],[[lab]+[f'{x:.7f}' for x in row]+[', '.join(m)] for lab,row,m in zip(labels,strong['rows'],strong['misses'])])
out.append('''## Additional verification

Both the unmodified starter and installed reference passed the tiny smoke. Run check.sh audit 1182603287 for the separate Docker probes. Across the first replicate in every regime on both roots, all 80 true fields scored zero. Malformed dtype, shape, nonfinite values, negative or excessive distances, time regression, reversed ranks and reversed doses were rejected. Maximum errors were 4.45e−16 for probability mass, 6.67e−16 for unit ray length, 1.20e−14 for score linearity and 7.08e−16 between analytic optics and the trusted marker readout. A central directional finite difference across all five intervals disagreed with the analytic bin derivative by at most 3.21e−10.

Public hashes and the anonymity review are in PUBLIC-HANDOFF.md. The archived verifier and prior Role A files are under round0. The submitted tests are the Role A verification suite. Independent Role B evaluation and a new live solver trial have yet to run.''')
(A/'A-REPORT.md').write_text('\n'.join(out)+'\n')
status=json.loads((A/'round0/A-STATUS.json').read_text())
status.update(round=1,wrong_controls_failed=len(controls),strong_baseline_failed_regimes=nreg,
              strong_baseline_failed_pooled_axes=len(strong['misses'][-1]),
              real_system_mechanisms=['neural dual potential and autograd rays','irreversible lagged dose transport','causal early-aliquot endpoint recovery','paired barcodes with temporal carry','48-marker order and substrate conservation'],
              oracle_runs={k:res[k]['reward'] for k in runs},controls={k:res[k]['reward'] for k in controls},
              min_verifier_runtime_factor=round(min(720000/res[k]['ms'] for k in runs),3),
              min_margin_percent=round(min(min(m) for k in runs for m in res[k]['margin']),3),
              max_margin_percent=round(max(max(m) for k in runs for m in res[k]['margin']),3))
(A/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
