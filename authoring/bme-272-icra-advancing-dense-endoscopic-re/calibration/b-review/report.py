from audit import *
from statistics import mean

names = ['Position (mm)', 'Rotation (deg)', 'Depth (mm)', 'Normal (deg)', 'RGB']
groups = ['nominal sweep','steep folds','weak tissue texture','fast excursion','depth dropout',
          'moving glints','high stereo noise','offset drift','oblique calibration',
          'exposure swings','flying pixels','mixed stress']
dev = ['dev1','dev2']
fresh = ['fresh1','fresh2']
controls = ['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
limits = bounds['LIMIT']
caps = bounds['WORST']
scores = {}
records = []
slack = []
slow = 0
for run in dev+fresh+controls:
    raw = Path('runs/final/'+run+'.log').read_text()
    reward, seconds, peak = re.findall(r'reward=(\S+) elapsed=(\d+) peak=(\d+)',raw)[0]
    assert float(reward)==float(run not in controls)
    assert int(peak) < 3*1024**3
    if run not in controls:
        previous = Path('runs/'+run+'.log').read_text()
        assert [x for x in raw.splitlines() if x.startswith('group ')] == [x for x in previous.splitlines() if x.startswith('group ')]
        slow = max(slow,int(seconds)+1)
    data = [list(map(float,line.split()[2:])) for line in raw.splitlines() if line.startswith('group ')]
    if not data:
        assert run in controls[:2] and 'starter module' in raw
        msg = 'rejected at integration check | — | —'
    else:
        assert len(data)==12 and all(len(row)==5 for row in data)
        pool = [mean(col) for col in zip(*data)]
        worst = [max(col) for col in zip(*data)]
        for tag, ref in [('pooled',pool),('maximum',worst)]:
            logged = [float(x) for x in re.search(tag+' (.*)',raw)[1].split()]
            assert len(logged)==5 and max(abs(x-y) for x,y in zip(logged,ref)) < 1e-12
        scores[run] = (data,pool,worst)
        counts = [sum(x>b for x,b in zip(row,caps)) for row in data]
        count2 = sum(c>=2 for c in counts)
        misses = [names[i].split()[0] for i in range(5) if pool[i] > limits[i]]
        msg = f"{', '.join(misses) or 'none'} | {sum(counts)}/60 | {count2}/12"
        if run == controls[-1]:
            killed = count2
            assert killed>=4 and len(misses)>=2
        assert (not misses and sum(counts)==0) == (run not in controls)
    records.append(f'| {run} | {reward} | {seconds} | {int(peak)/1048576:.1f} | {msg} |')
assert slow<=120 and scores['dev1']==scores['dev2'] and scores['fresh1']==scores['fresh2']
assert Path('runs/final/solved_smoke.log').read_text().count('True')==3
body = Path('design.md').read_text().rstrip() + '\n'+'\n'.join(records)+f'''

Times are integer shell seconds including installation. Allowing another second for rounding, the 600 s verifier budget gives at least {600/slow:.2f}× headroom. The same full-precision regime scores recurred for both pairs. The development seed was 272450 and the frozen independent seed was {Path("fresh.seed").read_text().strip()}.

## Quantitative checks

Margins are 100 × (1 − error / ceiling). The worst row for an axis is the maximum of its 12 arithmetic regime means. It can come from a different regime for each metric. The same ceiling applies separately to each regime. Binary checks have no percentage margin. The independent audit recomputed all 65 decisions per scored run from the individual rows.

| Scope | Axis | Ceiling | Dev | Margin | Independent | Margin | Static | Strong |
|---|---|---:|---:|---:|---:|---:|---:|---:|
'''
for j,lim in enumerate([limits,caps],1):
    for i,name in enumerate(names):
        row = ['pooled' if j==1 else 'worst',name,str(lim[i])]
        for r in ['dev1','fresh1']+controls[2:]:
            x=scores[r][j][i]
            row.append(f'{x:.7f}')
            if r not in controls:
                margin=100*(1-x/lim[i])
                slack.append(margin)
                row.append(f'{margin:.2f}%')
        body+='| '+' | '.join(row)+' |\n'
body+='''
## Regime check of the strong control

The last column counts distinct ceilings exceeded within that regime. All values are unaligned and in the units above. The raw scores in runs/final/ also retain every oracle and static row.

| Acquisition | Position | Rotation | Depth | Normal | Color | Failed |
|---|---:|---:|---:|---:|---:|---:|
'''
for i,row in enumerate(scores[controls[-1]][0]):
    body+='| '+groups[i]+' | '+' | '.join(f'{x:.7f}' for x in row)+' | '+str(sum(x>b for x,b in zip(row,caps)))+' |\n'
Path('A-REPORT.md').write_text(body)
print('range', min(slack),max(slack), 'regimes',killed)
assert min(slack)>=15 and max(slack)<=24
status=dict(status='ready_for_b',task_id=seed['task_id'],subdomain=seed['subdomain'],stack=seed['stack'],
            gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],
            real_system_mechanisms=['metric RGB-D backprojection and finite-difference normals',
            'rigid tracking with exposure and spatial disparity calibration',
            'multi-view surface fusion and oriented Gaussian inspection rendering'],
            wrong_controls_failed=4,strong_baseline_failed_regimes=killed)
Path('A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
