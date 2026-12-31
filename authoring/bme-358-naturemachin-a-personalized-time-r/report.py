import json,re,sys,hashlib
from pathlib import Path
root=Path(__file__).resolve().parent
task=root.parents[1]/'tasks'/root.name
spec=json.loads((root/'seed_spec.json').read_text())
exec((task/'tests/limits.py').read_text())
def load(name):
    s=(root/'runs'/(name+'.log')).read_text().splitlines()
    data=json.loads(s[0]) if s[0].startswith('{') else {}
    _,t,_,mem=s[-3].split()
    assert s[-2]=='reward '+s[-1]
    data.update(seconds=float(t),bytes=int(mem),reward=float(s[-1]))
    return data
names=['Geometry','Focal','Quiet','Motion','Volume']
def worst(rec):
    return list(map(max,zip(*rec['regimes'])))
def failures(vals,limits):
    return [n for n,v,u in zip(names,vals,limits) if v>u]
def values(vals):
    return ' | '.join(f'{x:.7f}' for x in vals)
def table(header):
    return '| '+' | '.join(header)+' |\n|'+'---|'*len(header)+'\n'
def row(*x):
    return '| '+' | '.join(map(str,x))+' |\n'
def write(text):
    global body
    body+=text
body="""# Role A engineering report

## Scope and integration

The task is inverse reconstruction of one left-ventricular 3D+t cine study per call. It retains the pinned conditional decoder, its learned attribute projection, sinusoidal queries, latent memory and temporal attention. The low-dimensional dense output expands into two closed 130-vertex surfaces in mm. The decoder sees a complete beat of 24 frames. The test workload spans 384 subjects, 9,216 frames and 2,396,160 material observations before masking. It requires no external data or downloads.

The full training entry imports absent utilities and expects cohort-specific HDF5. The independent decoder is executable. The compact head was fitted once with synthetic ventricular modes of size, thickness, ellipticity, radial shortening, long-axis motion and torsion. See train.py, train.log, the supplied source links and PROVENANCE.md. No training or convergence decision occurs at evaluation. This is a synthetic inverse problem, with no claim to clinical validation, a recreation of the paper's cohort performance or full-wave cardiac mechanics.

The base is bmebench-base-physics-robotics:arm64. CPU suffices. The worker calls CAE.recover in the cleaned model. The grader checks SHA-256 of the decoder prefix and weights, loads the verified prefix independently, generates the latent-conditioned reference for each hidden heart, and invokes the same decoder again on every returned code. The only writable extension point is below the marker. The reference evaluates a batch of perturbed codes to identify a local mesh tangent space. A standalone file cannot affect the fixed entry point.

## Inference and test design

Observed tracks superpose bulk respiratory translation, ring-specific stack slips, noise, false sector tracking, a moving shadow, individual loss and slice dropout. Each heart has weak diffuse motion outside the atlas plus a localized contraction deficit, with shear, phase variation, circumferential and longitudinal motion and attenuated outer amplitude. Within each regime the relative angular shadow is stratified. Regime definitions are in tests/phantom.py. The twelve rows differ jointly in velocity direction, timing, width, transmural gain and observation corruption.

The oracle estimates translations as nuisance variables with robust weights, initially registers the conditional model, searches for a regional defect using visibility-normalized matched responses and refines both the personal code and the spatial pulse. It eliminates translations by a Schur complement. Its symmetric packet and constant local direction ratios only approximate the asymmetric, spatially varying ground truth. The oracle only receives the observations, subject attributes and the public decoder. Its trade-off is between attributing motion to anatomy, regional dysfunction, tracking faults and scanner drift.

The verifier uses a separate interpreter and a numeric response channel. It checks both signed volumes, homologous wall vectors and every corresponding face. Errors are computed over all tracks including dropouts. See CONTRACT.md for units, seam, poles, wraparound, mask inclusivity, aggregation and hard bounds. There is no speed score.

## Determinism and resources

"""
suites=[]
write(table(['Suite','Seed','Run','Reward','Seconds','Peak GiB','Timeout ratio','Output SHA-256']))
for tag,title,seed in [('dev','Development',12549),('hold','Unseen',int((root/'final.seed').read_text()))]:
    pair=[]
    for num in (1,2):
        rec=load('final'+tag+str(num))
        assert rec['reward']==1 and rec['seconds']<=120 and rec['bytes']<3*2**30
        pair.append(rec)
        write(row(title,seed,num,rec['reward'],rec['seconds'],round(rec['bytes']/2**30,3),round(600/rec['seconds'],2),rec['digest']))
    for k in ['digest','pooled','regimes','minima']:
        assert pair[0][k]==pair[1][k]
    suites.append(pair[0])
write("""
Peak is cgroup memory.peak in a 3 GiB container with swap disabled. CPU-only, zero GPU allocation. Times span verification through scoring. The second suite uses an independently drawn seed under the same twelve stress families. Outputs including code and displacement arrays were hashed as little-endian float64 in call order. This tests reproducibility and seed generalization, with no independent clinical validation.

## Quantitative locks

Headroom is 100 × (limit − error) / limit. Worst is the largest of twelve regime means separately for each error. Per-regime means are listed below, with full precision in runs/final*.log.

""")
write(table(['Lock','Axis','Cap','Dev','Margin','Unseen','Margin']))
for label,limits,get in [('Pooled',POOL,lambda r:r['pooled']),('Worst',WORST,worst)]:
    for j,lim in enumerate(limits):
        vals=[]
        for r in suites:
            x=get(r)[j]
            gap=100*(1-x/lim)
            assert 15 <= gap <= 24, (label,names[j],gap)
            print(label,names[j],gap)
            vals.extend([f'{x:.7f}',f'{gap:.2f}%'])
        write(row(label,names[j],lim,*vals))
write('\nAll discrete checks require zero violations. The minimum face dot ratio uses the squared reference normal for normalization. The wall projection divides by the reference wall length.\n\n')
write(table(['Suite','Output errors','Face failures','Wall failures','Volume failures','Min face ratio','Min wall mm','Min cavity mL','Min wall mL']))
for name,r in zip(['Dev','Unseen'],suites):
    assert min(r['minima'])>0
    write(row(name,0,0,0,0,values(r['minima'])))
write("""
## Negative controls

The untouched workspace and the standalone alternative never implement the registered inverse. The static control decodes the population center without a residual field. The strong control performs 16 alternating robust registration steps, finite-difference sensitivity through the real decoder, per-slice and global shift elimination, density-normalized cylindrical smoothing over both walls with adaptive shrinkage, partial deblurring and geometric backtracking. It meets the interface and geometry requirements. Its numerical errors determine failure. The 120 s authoring target applies to the oracle. The baseline also ran to completion within the verifier timeout.

""")
write(table(['Control','Reward','Seconds','Peak GiB','Pooled failures','Regimes failing 2+ errors']))
for ctrl in ['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']:
    v=load('final_'+ctrl)
    assert v['reward']==0
    if 'pooled' in v:
        errors=', '.join(failures(v['pooled'],POOL))
        count=sum(len(failures(r,WORST))>=2 for r in v['regimes'])
    else:
        errors,count='Unimplemented entry','N/A'
    write(row(ctrl,v['reward'],v['seconds'],round(v['bytes']/2**30,3),errors,count))
assert min(v['minima'])>0 and count>=4 and len(failures(v['pooled'],POOL))>=2
write('\nStrong control minima in the order of the safety table were '+', '.join(f'{a:.6f}' for a in v['minima'])+'.\n')
write('\n'+table(['Pooled control']+names))
for key in ['decoupled_or_static','strong_competent_baseline']:
    write(row(key,values(load('final_'+key)['pooled'])))
for title,s in zip(['Development','Unseen','Strong baseline'],suites+[v]):
    write('\n### '+title+' regime scores\n\n'+table(['Regime']+names+['Failed limits']))
    for i,x in enumerate(s['regimes']):
        write(row(i+1,values(x),', '.join(failures(x,WORST)) or 'None'))
write("""
## Reproduction

Use build.sh, then check.sh oracle 12549 finaldev1 and repeat with finaldev2. Use finalproof.sh for both held-out runs. For controls, pass the control filename, 12549 and final_ followed by the control filename to check.sh. Run audit.py for the public hashes. The final logs supersede exploratory measurements. The strong numerical baseline is a proxy, and no frontier-model trial was run by Role A.
""")
(root/'A-REPORT.md').write_text(body)
status=dict(status='ready_for_b',task_id=root.name,subdomain='T06_CPS',stack='physics-robotics',gpu_required=False,repo_url=spec['repo_url'],commit_sha=spec['head_sha'],real_system_mechanisms=['Conditional temporal ventricular mesh decoding','Joint latent registration and regional wall motion recovery','Respiratory and stack motion separation','Paired surface orientation and signed chamber volumetry'],wrong_controls_failed=4,strong_baseline_failed_regimes=count)
(root/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
