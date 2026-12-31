"""Produce the private report from raw verifier records, failing on stale data."""
from pathlib import Path
import ast
import json

base = Path(__file__).resolve().parent
task = base.parent.parent / 'tasks' / base.name
keys = ['wall_mm','area_err','strain_err','tag_mis','rough']
names = ['Wall mm', 'Area', 'Strain', 'Tag', 'Roughness px']
limits = {node.targets[0].id: ast.literal_eval(node.value)
          for node in ast.parse((task / 'tests/verify_main.py').read_text()).body
          if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
          and node.targets[0].id in ['POOLED_LIMITS','REGIME_LIMITS']}

def load(name, expected):
    path = base / 'repair' / (name+'.json')
    data = json.loads(path.read_text())
    log = path.with_suffix('.log').read_text().splitlines()
    assert float(log[2]) == expected and data['counts']['total']==73
    assert (data['counts']['pass']==73) == bool(expected)
    assert data['summary']['combined_peak_rss_mib'] <= 3072
    data['peak'] = int(log[1])/2**20
    assert data['peak'] < 3072
    if expected:
        assert data['summary']['total_elapsed_sec'] <= 120
    for c in data['cases'][8:]:
        k = next(k for k in keys if c['id'].endswith('_'+k))
        lock = 'POOLED_LIMITS' if c['family']=='pooled_slas' else 'REGIME_LIMITS'
        assert limits[lock][k] == c['limit'], (name,k,c)
        assert (c['value'] <= c['limit']) == c['passed']
    return data

def table(headers, rows):
    def fmt(values):
        return '| ' + ' | '.join(map(str, values)) + ' |'
    output.extend(['',fmt(headers), fmt(['---'] * len(headers)), *map(fmt,rows),''])

def score(d,k,pooled):
    return max((c for c in d['cases'][8:] if c['id'].endswith('_'+k) and
                (c['family']=='pooled_slas') == pooled), key=lambda c:c['value'])

def failures(d):
    return [v['fail'] for k,v in d['families'].items() if k.startswith('R')]

output = [(base/'report-intro.md').read_text(),'''On the last development pair the coarse fixed and moving gradient norms were 0.03119 and 0.02823. Fine norms were 0.00905 and 0.00816. The learned update changed wall motion by up to 0.000624 pixels. Both starter and repaired smoke checks passed. See repair/path-prior.log and repair/preliminary/final-path.log.

## Verification

The development seed was 20261231. Exploratory seeds 211451, 493192 and 945232 tested cycle selection during development. The first calibration on 20270101 and the subsequent run on 20270102 both cleared all 73 checks, but the latter left only 13.29% pooled wall margin. Those two seeds are development evidence. Increasing angular and transmural regularization and allowing a wider final phase scale reduced pooled wall error there from 0.086706 to 0.080226 mm and pooled strain error from 0.016821 to 0.015506. The old results are retained in repair/preliminary. The solver was then frozen. Seeds 20270103 through 20270105 were used to check variation. Seed 20270104 had true R09 mean roughness 0.020490 and measured 0.020826. The initial 0.0223 regime guard would leave even ground truth only 8.1% margin. On the next stress draw, 20270106, the oracle passed all checks but area and roughness margins fell to 10.52% and 12.67%. The final regime roughness guard is 0.0275, still tighter than the original 0.0435. The joint calibration keeps the pooled limits tight and allows real curvature. The same encoder ran throughout this calibration. The independent master seeds 20270107 and 20270108 were first exercised after freezing the solver and all limits in repair/locked.sha256. The second holdout checks sampling variation after the first gave 24.51% pooled roughness headroom. Both full suites are reported. All seeds are retained. The generator and tests run inside ephemeral ARM64 Docker containers offline with two CPUs, all four thread limits of two, a 3 GiB hard memory cap and no additional swap.

Loss margin is 100 times one minus the observed loss divided by its limit. Worst selects the largest of the 12 regime means separately for each axis. Pass decisions use full precision. Each repeat reproduced all 65 floating-point scores and the guard extrema exactly.''']
runs = {}
for seed in ['dev','20270107','20270108']:
    first,second = [load(f'oracle-{seed}-v{i}',1) for i in [1,2]]
    assert first['cases'][5:] == second['cases'][5:]
    assert first['summary']['regimes']==second['summary']['regimes']
    runs[seed] = [first,second]
dev, *stress = [group[0] for group in runs.values()]
fresh = stress[0]
rows = []
for pooled in (True, False):
    for k, label in zip(keys,names):
        row = ['Pooled' if pooled else 'Worst', label]
        for d in [dev,stress]:
            c=score(d,k,pooled) if d is dev else max((score(v,k,pooled) for v in d),key=lambda case:case['value'])
            if d is dev:
                row.append(c['limit'])
            margin=100*(1-c['value']/c['limit'])
            print(row[:2], c['family'][:3], round(margin,3))
            row.extend([f"{c['value']:.6f}",f"{margin:.2f}%"])
        rows.append(row)
table(['Lock','Axis','Limit','Dev','Margin','Largest holdout loss','Margin'],rows)

output.append('For each lock the fresh result above is the largest loss across the two holdouts. Neither draw is averaged with the other for grading. The binding margin on an axis is the smaller of its pooled and worst-regime margins. A looser secondary guard can have more headroom, particularly on slices with low physical curvature.')
rows=[]
for seed,group in runs.items():
    row=[seed]
    for k in keys:
        loss=max(score(group[0],k,lock)['value']/score(group[0],k,lock)['limit'] for lock in (True,False))
        row.append(f"{100*(1-loss):.2f}%")
    rows.append(row)
rows.append(['Holdouts, minimum',*[f"{min(float(row[i][:-1]) for row in rows[1:]):.2f}%" for i in range(1,6)]])
table(['Binding margin',*names],rows)
rows=[]
for seed,group in list(runs.items())[1:]:
    for lock in (True,False):
        margins=[score(group[0],k,lock) for k in keys]
        rows.append([seed,'Pooled' if lock else 'Worst',*[f"{100*(1-c['value']/c['limit']):.2f}%" for c in margins]])
table(['Holdout','Lock',*names],rows)
def extrema(d):
    vals=d['summary']['regimes'].values()
    return [min(r['min_detJ'] for r in vals), max(r['max_norm'] for r in vals)]
table(['Guard','Requirement',*runs],[
    ['Minimum wall determinant','≥0.39', *[extrema(d)[0] for d in [dev,*stress]]],
    ['Maximum wall motion','≤17 px', *[extrema(d)[1] for d in [dev,*stress]]],
    ['Nonfinite fields or failed bounds','0',0,0,0],
    ['Integrity and interface checks','5/5',*(['5/5']*3)],
    ['Feature repeat max difference','≤1e-5',*[d['cases'][3]['detail'].split('=')[-1] for d in [dev,*stress]]]])
rows=[]
for seed,group in runs.items():
    for i,d in enumerate(group,1):
        s=d['summary']
        t=s['total_elapsed_sec']
        rows.append([seed,i,'73/73',1.0,s['extract_elapsed_sec'],t,round(600/t,1),s['combined_peak_rss_mib'],round(d['peak'],2)])
table(['Suite','Run','Checks','Reward','Extract s','Total s','Timeout factor','RSS MiB','Cgroup MiB'], rows)

output.append('### Other stress measurements with the same encoder')
output.append('The calibration logs below are compared with the final limits using unrounded scores. Each draw contains 72 new pairs. Columns show the smaller margin across the two locks. The raw records preserve their original ceilings.')
rows=[]
for seed in range(20270102,20270107):
    version = 'r1' if seed==20270106 else 'f1'
    d=json.loads((base/'repair'/f'oracle-{seed}-{version}.json').read_text())
    assert d['counts']['pass']==73
    row=[seed]
    for k in keys:
        ratio=max(score(d,k,lock)['value']/limits['POOLED_LIMITS' if lock else 'REGIME_LIMITS'][k] for lock in (True,False))
        assert ratio <= 1
        row.append(f"{100*(1-ratio):.2f}%")
    rows.append(row)
table(['Seed',*names],rows)
harbor = base/'repair/harbor/locked-oracle'
verifier = next(harbor.glob('*/verifier/results.json'))
hr = json.loads(verifier.read_text())
assert hr['cases'][5:] == dev['cases'][5:]
assert float(verifier.with_name('reward.txt').read_text())==1
assert json.loads((harbor/'result.json').read_text())['stats']['n_errored_trials']==0
output.append(f"Native Harbor 0.28.0 returned 1.0 with 73/73 checks and zero exceptions. Verification took {hr['summary']['total_elapsed_sec']} seconds with {hr['summary']['combined_peak_rss_mib']} MiB combined peak RSS. The 65 scores and physical guard records match the manual development run.\n")
controls = ['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline','quadratic']
output.append('## Controls on the final development suite')
rows=[]
for control in controls:
    d=load(control+'-dev-v1',0)
    if control=='strong_competent_baseline':
        strong=d
    s=d['summary']
    rows.append([control,0.0,d['counts']['pass'],*[f"{s['pooled'][k]:.6f}" for k in keys],
                 sum(v>=2 for v in failures(d)),s['total_elapsed_sec'],s['combined_peak_rss_mib']])
table(['Control','Reward','Pass/73',*names,'Regimes ≥2 failures','Seconds','RSS MiB'],rows)
nfail=sum(v>=2 for v in failures(strong))
assert nfail>=4
output.append('''The unchanged starter and the standalone displacement estimator outside the required module fail the modification check. Both are graded through the same starter. The static control uses robust affine track regression. The strong baseline couples thin-plate initialization, wrapped tag residuals, spatial reference calibration, track reweighting and tensor cubic splines with bending regularization. It also exceeds the maximum displacement. The additional quadratic control is an exact copy of the independent solvability probe, which passed the old ceilings. It uses affine consensus and joint circular weighting. No control has been degraded. These measurements establish discrimination against the tested implementations only.''')
for label,d in [('Oracle',dev),*[(str(seed),group[0]) for seed,group in list(runs.items())[1:]],('Strong baseline',strong)]:
    output.append('### '+label)
    table(['Regime',*names,'Failed axes'],[[r[:3],*[f"{m[k]:.6f}" for k in keys],n] for (r,m),n in zip(d['summary']['regimes'].items(),failures(d))])
output.append('''## Reproduction

From this private directory run ./run build and ./trial oracle dev v1. Use 20270107 and 20270108 in place of dev for the fresh suites and v2 for the second run. The trial script substitutes the master seed only in a temporary test copy. Use each listed control name in place of oracle with dev and v1. Raw JSON and container logs are in repair/. The earlier evidence directory and pilot logs predate the repair. Run python3 audit.py to validate the public package and python3 summarize.py to check the numerical evidence. The public workspace remains CPU-only and exposes a single schema smoke fixture.''')
(base/'A-REPORT.md').write_text('\n'.join(output)+'\n')
print('strong baseline failed regimes',nfail)
