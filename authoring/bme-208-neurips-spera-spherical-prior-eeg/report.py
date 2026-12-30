import os, sys, json, re, ast
from pathlib import Path
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
seed=json.loads((a/'seed_spec.json').read_text())
grade=(t/'tests/grade.py').read_text()
pool, worst=[ast.literal_eval(re.search(r'^'+k+r' = np.array\((.*)\)$',grade,re.M)[1]) for k in ['POOL','WORST']]
labels=['Voltage','Latent','Relation','Power','Clock','Contact']
lines=[(a/'overview.md').read_text()]
def add(s=''): lines.append(s)
def log(k): return (a/'logs'/('final-'+k)).read_text().splitlines()
def parse(z): return {r.split()[0]:r.split()[1:] for r in z if r and r.split()[0] in ['worst','pooled','exceeded','elapsed','memory_peak']+[str(i) for i in range(12)]}
def mark(v,limit):
    h=100*(1-float(v)/limit)
    return f'{float(v):.6f} ({h:.2f}%)'
def table(head):
    add('| '+' | '.join(head)+' |')
    add('|'+'---|'*len(head))
def row(cells): add('| '+' | '.join(map(str,cells))+' |')
suites=['dev','fresh','holdout']
tests=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline','frequency']
add('## Oracle gates')
add()
add('The development seed is 740925. The independent stress seed is 376194829. After freezing the solver and verifying generalization, we calibrated the sensor ceilings to cover both sets with fair margins. A third seed, 421991, was reserved for an additional post-calibration replication. Only the SEED line differs. Each run starts from the pristine image and installs the solution again. All values are minimized. Percentages give (limit − measured) / limit × 100. Worst means the largest regime score on that axis. Diagnostic pooled scores are log losses in nats and the regime scores are root Brier errors.')
add()
data={}
for s in suites:
    one,two=log(s+'1'),log(s+'2')
    assert one[-3]==two[-3]=='1.0',s
    assert parse(one)['exceeded']==['0']*6
    assert one[:15]==two[:15],s
    data[s]=parse(one)
for category,limits in [('pooled',pool),('worst',worst)]:
    table([category.capitalize(),'Limit','Dev','Stress','Additional replication'])
    for i,name in enumerate(labels):
        row([name,limits[i]]+[mark(data[s][category][i],limits[i]) for s in suites])
    add()
add('All six oracle runs passed field agreement, finite values, ensemble size, dimensions, common reference, voltage range and probability gates. Those discrete gates admit zero violations. Each pair reproduced all 12 regime rows, aggregates and exceedance counts exactly.')
add()
table(['Run','Reward','Elapsed seconds','600 s / elapsed','Cgroup peak MiB'])
for s in suites:
    for n in ['1','2']:
        r=parse(log(s+n))
        sec=int(r['elapsed'][0])
        peak=int(r['memory_peak'][0])
        assert sec<=120 and peak<=3*2**30
        row([s+n,'1.0',sec,f'{600/sec:.2f}×',f'{peak/2**20:.1f}'])
add()
add('## Controls')
add()
add('The untouched and standalone controls fail before scoring because the packaged spatial extension remains unimplemented. The bypass contains an independent polynomial field implementation and a stand-alone static reconstruction. The in-package static estimator uses mean onset, prior incident noise covariance and a minimum-MSE spatial inverse. The strong control evaluates all start/contact combinations with a Gaussian spatial model and colored contact covariance, includes the full first-bank and overlap correction, then performs full temporal smoothing and 24 posterior draws. The additional frequency control also accounts for mode-specific temporal variances in a finite cosine basis. It drops off-diagonal temporal covariance during hypothesis selection. Both use the same full trajectory solver as the oracle once decisions have been made.')
add()
table(['Control','Reward','Missed pooled ceilings','Regimes failing ≥2 axes','Seconds'])
for name in tests:
    out=log(name)
    assert out[-3]=='0.0'
    r=parse(out)
    if 'pooled' not in r:
        assert 'NotImplementedError' in out
        row([name,'0.0','Field gate','N/A',r['elapsed'][0]])
        continue
    axes=[k for k,x,l in zip(labels,r['pooled'],pool) if float(x)>l]
    fail=[j for j in range(12) if sum(float(x)>l for x,l in zip(r[str(j)],worst))>=2]
    if name=='strong_competent_baseline':
        assert len(axes)>=2 and len(fail)>=4
        strong=fail
    row([name,'0.0',', '.join(axes),len(fail),r['elapsed'][0]])
add()
table(['Control statistic',*labels])
for name in tests[2:]:
    r=parse(log(name))
    for kind in ['pooled','worst','exceeded']:
        row([name+' '+kind]+[f'{float(x):.6f}' if kind!='exceeded' else x for x in r[kind]])
add()
add('Strong baseline double failures in zero-based regimes '+', '.join(map(str,strong))+'. The additional frequency approximation fails on the pooled suite. Exact unrounded readings and the full per-regime matrix are in logs/final-*.')
add()
table(['Regime','Wiring','Band','Sites / leads','Dev clock','Dev contact','Strong clock','Strong contact'])
reg=ast.literal_eval(re.search(r'REGIMES = (\[.*?\n\])',(t/'tests/phantom.py').read_text(),re.S)[1])
for i,r in enumerate(reg):
    row([i,r[-2],r[-1],f'{r[0]} / {r[1]}']+[f'{float(x):.6f}' for d in [data['dev'],parse(log(tests[3]))] for x in d[str(i)][-2:]])
add()
add('## Reproduction and scope')
add()
add('The host ran ARM64 Docker with the authorized shared base and the exact requested development tag. All manual runs used auto-removal, no networking, 2 CPUs, all four thread environment variables at 2, and a 3 GiB cgroup limit. No GPU was exposed. The worker is unprivileged, while the image retains the default root user and capabilities. The 600-second timeout applies to the complete verifier. No Harbor agent session or independent frontier model trial was run. These controls demonstrate discrimination against the specified implementations only.')
add()
add('Build the environment directory under the tag in build.log. From this authoring directory, run `./run.sh oracle local`, `./run.sh oracle stress "$PWD/unseen"` and `./run.sh oracle replication "$PWD/holdout"`. For the controls substitute any name in the table for oracle, using distinct log names. The private installer reuses the spatial and encoder integration code for numerical controls. The public manifest is in PUBLIC-HANDOFF.md. The named notice and license in UPSTREAM-LICENSE.txt must accompany every distributed copy outside the blind runtime.')
(a/'A-REPORT.md').write_text('\n'.join(lines)+'\n')
status=dict(status='ready_for_b',task_id=a.name,subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['Spherical lead-field calibration with differential montages','Asynchronous acquisition and contact-fault inference','Continuous oscillatory source smoothing and conditional ensemble reconstruction','Frozen hybrid spatial-temporal attention and masked spectral relation scoring'],wrong_controls_failed=len(tests),strong_baseline_failed_regimes=len(strong))
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
