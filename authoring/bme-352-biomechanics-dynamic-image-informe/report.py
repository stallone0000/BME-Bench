from pathlib import Path
import json,re,ast
a=Path(__file__).resolve().parent
t=a.parent.parent/'tasks'/a.name
seed=json.loads((a/'seed_spec.json').read_text())
grade=(t/'tests/grade.py').read_text()
def limits(name):
    return ast.literal_eval(re.search(name+r' = np.array\((.+)\)',grade)[1])
pool,cap=limits('POOL'),limits('CAP')
class Trial:
    def __init__(self,name):
        self.name=name
        self.log=(a/'runs'/(name+'.log')).read_text()
        self.reward=float(self.log.split('reward\n')[1].splitlines()[0])
        self.mem=int(self.log.split('peak\n')[1].splitlines()[0])/2**30
        self.out=self.log.split('seconds')[0]
        if 'pooled' not in self.log:
            assert 'NotImplementedError' in self.log
            return
        self.time=float(self.log.split('seconds ')[1].split()[0])
        self.pool=list(map(float,self.log.split('pooled ')[1].splitlines()[0].split()))
        self.worst=list(map(float,self.log.split('worst ')[1].splitlines()[0].split()))
        rows=[r.split() for r in self.log.splitlines() if r.startswith('regime')]
        self.dice=min(float(r[8]) for r in rows)
        self.misses=[int(r[10]) for r in rows]
        self.byaxis=[[x for x,v,l in zip('FUSER',map(float,r[2:7]),cap) if v>l] for r in rows]
        assert [len(x) for x in self.byaxis]==self.misses
dev,dev2,fresh,fresh2=[Trial(x) for x in ['dev1','dev2','stress1','stress2']]
controls=[Trial(x) for x in ['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']]
strong=controls[-1]
n=sum(i>=2 for i in strong.misses)
assert all(y>x for x,y in zip(pool,strong.pool))
assert dev.out==dev2.out and fresh.out==fresh2.out
assert all(x.reward==1 and x.mem<=3 and x.time<=120 for x in [dev,dev2,fresh,fresh2])
assert all(x.reward==0 for x in controls) and n>=4
notes=['# Role A engineering report','''## System and evidence

One CPU-only task with 12 acquisition and tissue regimes of 112 subjects each. The verifier synthesizes registered reference slices, evolves heterogeneous growth with clamped plane-strain mechanics, and withholds the last scan. Each simulated subject has two possible mechanical explanations. The inferred properties must explain both the visible fraction and aliased displacement histories. Neither future images nor hidden field realizations are passed to the estimator.

PROVENANCE.md maps the paper to the pinned code and distinguishes the adaptations from the reported animal study. audit.py confirms seven upstream methods with matching syntax trees. The Piola kernel is compiled from the upstream expression and evaluated on the nonlinear branch. VectorTD retrieves time-specific mechanical states. The upstream alternating solve is ported to a reduced Galerkin space on 98 triangles. The transport module is incomplete in the starter. Its solution uses sparse assembly and the verifier independently assembles dense weak forms in a separate process with hash-checked starter modules. Both estimated trajectories must agree with replay to 1e-7 even when the branch has zero posterior weight. The private energy derivative discrepancy was below 7e-17 and the uniform reaction check gave 0.325 under both branches.

The reference fits two coupled growth models to cumulative scans. It estimates 16 tissue and trend scores together with 22 scanner nuisance amplitudes. Wide phase periods establish an initial fit. Subsequent refinements use wrapped residuals, a random intercept for damaged patches, within-patch contrasts and a regularized curvature correction for model averaging. This is a deterministic preclinical phantom benchmark. It does not reproduce the full resolution study, provide validated patient forecasts or establish a frontier-model pass rate.

## Dual locks

F, U, S, E, R denote fraction, displacement, Piola tensor, log stiffness and the joint terminal log rates. Error headroom is 100 × (limit − measured) / limit. Worst is the largest regime mean on each axis. Values below are rounded only for display.''']
for attr,ls in [('pool',pool),('worst',cap)]:
    table=['| '+attr.title()+' | Limit | Dev | Margin | Independent | Margin |','|---|---:|---:|---:|---:|---:|']
    for name,x,y,l in zip('FUSER',getattr(dev,attr),getattr(fresh,attr),ls):
        p,q=100*(1-x/l),100*(1-y/l)
        print(attr,name,round(p,2),round(q,2))
        table.append(f'| {name} | {l:g} | {x:.8f} | {p:.2f}% | {y:.8f} | {q:.2f}% |')
    notes.append('\n'.join(table))
notes.append(f'''All five pooled margins and four of the five worst-regime margins fall inside the 15–24% target in both suites. The independent worst-regime stiffness guard has 26.42% headroom. The pooled stiffness limit is tighter. The guard reflects variation in the earlier calibration probe, whose worst stiffness error was 0.0163145. It was left frozen for independent testing.

Every subject must meet Dice ≥ 0.70 at the strict 0.25 cutoff. Minima were {dev.dice:.6f} and {fresh.dice:.6f}, respectively. Both suites had zero invalid arrays, out-of-bounds calibrations, replay discrepancies over tolerance or determinant violations. Each branch uses a clamped boundary and clipped [0,1] fractions. The physical determinant must remain in [0.60,1.45] including the small-strain branch. These are hard acceptance checks.

## Repeated ARM64 runs

The development seed was 352. A preliminary calibration probe at 20270103 motivated revised regime caps. The final independent stress seed was 20270104 with the same generator and thresholds. The private stress directory changes only the seed. Each pair gave identical printed regime scores, including all five errors and Dice. Harbor 0.28.0 loaded the task definition successfully. The private verify.sh runner uses the tagged development image and runs fresh CPU containers with networking disabled and a 3 GiB memory limit. The logs in runs/ include cgroup memory.peak and complete per-regime metrics.''')
table=['| Run | Reward | Seconds | Peak GiB | Timeout factor |','|---|---:|---:|---:|---:|']
for x in (dev,dev2,fresh,fresh2):
    table.append(f'| {x.name} | {x.reward} | {x.time} | {x.mem:.3f} | {600/x.time:.2f}× |')
notes.append('\n'.join(table))
notes.append('## Wrong controls')
table=['| Control | Reward | Pooled errors F U S E R | Regimes failing any cap | Failing ≥2 |','|---|---:|---|---:|---:|']
for x in controls:
    if hasattr(x,'pool'):
        summary=' '.join(f'{v:.7f}' for v in x.pool)
        table.append(f'| {x.name} | {x.reward} | {summary} | {sum(i>0 for i in x.misses)} | {sum(i>=2 for i in x.misses)} |')
    else:
        table.append(f'| {x.name} | {x.reward} | Missing calibration entry implementation | — | — |')
notes.append('\n'.join(table))
notes.append('''The untouched workspace and a standalone log-odds forecaster leave MisfitTD unfinished. The static control runs complete mechanics and transport on the prior centers with equal model weights. The strong control uses the correct nonlinear and small-strain models, exact transport, 38-dimensional regularized joint fits, repeated numerical Jacobians, wide-to-narrow phase continuation, Huber then Cauchy weighting, and curvature-adjusted model averaging. It treats contamination pointwise. The reference estimates patch correlation. All implementations and launchers are private in a-controls/.''')
notes.append('Strong baseline cap failures by zero-based regime are '+', '.join(f"{i} ({', '.join(v)})" for i,v in enumerate(strong.byaxis) if v)+'.')
(a/'A-REPORT.md').write_text('\n\n'.join(notes)+'\n')
status=dict(status='ready_for_b',task_id=a.name,subdomain=seed['subdomain'],stack=seed['stack'],gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],real_system_mechanisms=['plane-strain equilibrium and stress feedback','reference-domain diffusion and proliferation','longitudinal inverse calibration and mechanical model averaging'],wrong_controls_failed=4,strong_baseline_failed_regimes=n)
if __name__=='__main__' and __import__('sys').argv[1:]==['publish']:
    (a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
