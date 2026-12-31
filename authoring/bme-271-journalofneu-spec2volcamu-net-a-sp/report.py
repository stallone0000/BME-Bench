from pathlib import Path
import json, ast, re
a = Path(__file__).resolve().parent
t = a.parents[1]/'tasks'/a.name
src=(t/'tests/verify.py').read_text()
pool,cap = [ast.literal_eval(re.search(key+r' = np.array\((.+)\)',src)[1]) for key in ('pool','cap')]
def read(name):
    text=(a/'runs'/name).read_text().strip().splitlines()
    d={'score':text[-1],'group':[]}
    for row in text:
        if row.startswith('group '):
            d['group'].append(list(map(float,row.split()[2:])))
        if row.startswith(('mean ','peak ')):
            d[row.split()[0]]=list(map(float,row.split()[1:]))
        if row.startswith(('digest ','seconds ','memory_bytes ')):
            d[row.split()[0]]=row.split()[1]
    return d
def table(head,rows):
    return '\n'.join('| '+' | '.join(map(str,r))+' |' for r in [head,['---']*len(head)]+rows)+'\n\n'
def nums(v):
    return [f'{x:.8f}' for x in v]
axes='Source Volume Structure Active Quiet'.split()
def failures(d):
    return [[k for k,v,c in zip(axes,r,cap) if v>c] for r in d['group']]
s=json.loads((a/'seed_spec.json').read_text())
fresh=(a/'fresh.seed').read_text().strip()
out=f"""# Role A engineering report

## Decision and scope

The offline CPU variant uses a reduced, analytically weighted encoder and tissue-gated scan. The upstream model supplies the three parallel convolution paths, pointwise SiLU fusion, temporal attention and the four-way spatial sequence transformation. See PROVENANCE.md for the pinned lineages and departures from the trained system. No training, patient records, downloads, CUDA device or full-resolution replication is involved. The seed's GPU preference was waived under the CPU clause based on the measured verification cost.

The fixed instrument transforms true regional spectrograms into calibration and query targets, and separately transforms submitted estimates into predicted volumes. Each query has a 20-second spectral history ending six seconds before acquisition. Atlas projection and the scan generate six overlapping regional maps on a 6 × 16 × 16 slab. Each hidden subject contributes 48 paired calibration epochs and 96 unlabeled queries. All 120 subjects together score 11,520 single volumes per suite.

A private comparison in linkage.py loads the original forward definitions from the two read-only source files. With the unused channels set to zero in the original wider branches, the trimmed encoder gave zero maximum absolute difference. The directional scan with the CPU recurrence also matched exactly. The convolutional residual, attention residual and recurrent contribution had RMS 0.3520, 0.7147 and 2.7185 respectively on seeded test inputs. The comparison covers the adapted blocks, not the learned end-to-end model.

The verifier authenticates instrument.py and checks model.py's syntax after replacing only the two hook bodies with pass. The parent executes the cascade with two array-only worker interfaces. It alone makes the features, regional basis and final images. The second worker sees responses rather than raw scalp data. This enforces the integration path for ordinary implementations, without claiming process security against malicious submissions. Contract checks cover zero-based indexing, half-open clock and frequency bins, slice order and spacing, NaN semantics, convolution and scan boundaries, evidence availability, local statistics, zero padding, cut points and aggregation. As no ranks or peak picking determine grades, equality at a ceiling passes.

## Reference

The front end estimates broadband corruption with spectral differences. It iteratively imputes missing observations, registers spectral templates against the empirical signal subspace and uses residual covariance to estimate the full interference patterns. Weighted joint estimation and spectral cross-moments refine the sources. The final smoother incorporates marginal frame precision. In calibration, the spatial fit includes a nuisance intercept. Leave-one-out errors flag corrupted scans across regions. Robust regional fits average plausible response profiles over timing, dispersion and undershoot.

An early pilot had 13.34% structural margin on seed 1234448782. This motivated frame-dependent uncertainty and joint scan rejection. That first stress seed then gave 0.01726007 pooled structural loss. Seed 2999011003 confirmed stable pooled errors but gave worst-case structure and active margins of 12.14% and 12.63%. After that pilot only these two per-regime ceilings changed, from 0.0272 and 0.150 to 0.0283 and 0.155. This leaves 15.56% and 15.45% on that pilot. Both pilot scores and the old controls are retained separately. The final independent seed {fresh} was drawn after refinement. The same generator and limits apply to both suites. Only the seed differs. Seeds and all scores remain private.

## Verification

Build with `docker build -t bmebench-a-{a.name}:dev environment` from the task directory. From this directory use `./run.sh reference dev` or `./run.sh reference fresh`. Replace reference with a control name for controls. Each disposable container has two CPUs, a 3 GiB memory limit with no extra swap, all four requested thread variables, no network, and read-only input mounts. The verifier lowers thread counts internally. The image uses the specified ARM64 base. The task manifest validates with Harbor 0.28.0. A direct Docker check also ran the one public smoke with the reference.

"""
rows=[]
suites={}
for suite,seed in [('dev','50819'),('fresh',fresh)]:
    d,e = [read(suite+str(i)) for i in (1,2)]
    assert d['digest']==e['digest'] and d['group']==e['group'] and len(d['group'])==12
    suites[suite]=d
    for i,r in enumerate((d,e),1):
        assert r['score']=='1.0'
        sec=float(r['seconds'])
        mem=int(r['memory_bytes'])/2**30
        assert sec<120 and mem<3
        times = (a/'runs'/f'{suite}{i}.time').read_text()
        minutes,seconds = re.search(r'real\s+(\d+)m([.\d]+)s',times).groups()
        wall = 60*int(minutes)+float(seconds)
        assert wall<120
        rows.append([suite+str(i),seed,r['score'],f'{sec:.3f}',f'{wall:.3f}',f'{600/wall:.2f}×',f'{mem:.3f}',r['digest']])
out+=table(['Run','Seed','Reward','Workload seconds','Docker seconds','600 s ratio','Peak GiB','SHA-256 of activity, coefficients and images'],rows)
out+='Workload time starts at entry to verification after imports. Docker time spans the entire run, including the reference installation, Python startup and cleanup. Ratios use Docker time. Peak memory comes from the container cgroup. Two consecutive runs per seed have identical output bytes.\n\n'
out+='## Margins\n\nAll five errors are minimized. Headroom is 100 × (limit − measured) / limit. The worst lock uses the maximum of the twelve regime means separately on each axis.\n\n'
rows=[]
for key,lim in [('mean',pool),('peak',cap)]:
    for i,k in enumerate(axes):
        row=[key,k,lim[i]]
        for d in suites.values():
            v=d[key][i]
            h=100*(1-v/lim[i])
            row.extend([f'{v:.9f}',f'{h:.2f}%'])
            print(key,k,h)
        rows.append(row)
out+=table(['Lock','Axis','Limit','Dev','Margin','Fresh','Margin'],rows)
out+=table(['Discrete invariant','Both suites','Allowance'],[
    ['Correct floating types, shapes and finite outputs','Pass','0 violations'],
    ['Activity in [−2,2] and coefficients in [−4,4]','Pass','0 violations'],
    ['Off-mask output exactly zero','Pass','0 violations'],
    ['Unchanged instrument and cascade outside hooks','Pass','0 violations'],
    ['Failed regime ceilings','0','0']])
out+='## Mechanical controls\n\n'
rows=[]
for name in ['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']:
    b=read(name)
    assert b['score']=='0.0'
    if 'mean' in b:
        hits=failures(b)
        rows.append([name,b['score'],*nums(b['mean']),sum(bool(k) for k in hits),sum(len(k)>=2 for k in hits)])
    else:
        assert 'NotImplementedError' in (a/'runs'/name).read_text()
        rows.append([name,b['score'],*['—']*5,'interface','interface'])
out+=table(['Control','Reward',*axes,'Failed regimes','≥2 misses'],rows)
n=sum(len(k)>=2 for k in hits)
assert n>=4
out+='The starter and standalone volume predictor reach the unimplemented encoder. The bypass supplies a direct dual ridge predictor outside the required path. The static implementation inverts the centered nominal dictionary and applies one fixed delay kernel. The strong control detects lead faults, removes broadband gain, estimates coherent residual modes with iterative imputation, fits joint electrode-level Huber IRLS with noise weighting, smooths temporally, regresses spatial modes with an intercept and tunes robust smooth kernel fits using approximate leave-one-out errors. None use ground truth. Full-precision measurements, including the worst error for each control, are in runs/.\n\n'
out+='## Regime audit\n\nEach cell gives errors in the order source, volume, structure, active, quiet. Misses refer to the per-regime limits alone.\n\n'
names=['Mixed drift','Spectral displacement','Dense coherent pickup','Electrode loss','Transient bursts','Heteroscedastic noise','Late response and bad pairs','Early response and bad pairs','Broad overlapping bands','Shift and dropout','High transient pickup','Combined stress']
rows=[]
for i,label in enumerate(names):
    rows.append([i,label,*[', '.join(nums(r['group'][i])) for r in [*suites.values(),b]],', '.join(hits[i]) or 'none'])
out+=table(['Index','Stress','Dev','Fresh','Strong','Strong misses'],rows)
out+='All reported controls ran on the development suite. This measures separation against the specified numerical controls. No frontier-model trial has been run.\n'
(a/'A-REPORT.md').write_text(out)
print('strong',n)
out+="""
## Reading the margins

All five pooled axes have 17.98–21.38% margin over the two suites. All five development worst-case guards and four out of five fresh worst-case guards are also in the 15–24% target band. Fresh worst-case structure has 26.20% margin, above the preferred band and below the 28% outer limit. Its pooled margin is 21.21%. The earlier stress pilot reached a structural error of 0.02389725 against the same final 0.0283 guard. Tightening this guard to accommodate the easier fresh realization would remove the requested 15% protection for that pilot. The solver and limits were held fixed after drawing the final seed.

A separate numerical check recomputed the five errors including explicit zero-padded 3-D windows on a perturbed phantom. They agreed with the grader. See check_metric.py and runs/metric-smoke. The test inputs are transformed spectral contrasts. Transfer to measured EEG or clinical volumes is outside this benchmark.
"""
(a/'A-REPORT.md').write_text(out)
