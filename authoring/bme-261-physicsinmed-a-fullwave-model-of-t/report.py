from pathlib import Path
import json
import re
import numpy as np
home = Path(__file__).resolve().parent
task = home.parents[1]/'tasks'/home.name
def parse(name):
    text=(home/(name+'.log')).read_text().splitlines()
    result = {line.split()[0]: np.array(list(map(float,line.split()[1:]))) for line in text if line.split() and line.split()[0] in ('elapsed','peak_bytes','reward','pool','max')}
    result['regime']=np.array([list(map(float,line.split()[2:])) for line in text if line.startswith('regime ')])
    return result
def fmt(values):
    return ' | '.join(f'{x:.7g}' for x in values)
src=(task/'tests/grade.py').read_text()
limits={k:np.fromstring(re.search(k.upper()+r' = np.array\(\[(.*?)\]',src)[1],sep=',') for k in ('pool','worst')}
names=['Quiet','Strength','Cross-talk','Detail','Loss','Delay']
def margins(data):
    return np.array([100*(1-data[key]/limits[lim]) for key,lim in [('pool','pool'),('max','worst')]])
if __name__ == '__main__':
    for f in sorted(home.glob('*.log')):
        d=parse(f.stem)
        if 'pool' in d:
            print(f.name,d['elapsed'],d['reward'],np.sum(d['regime']>limits['worst'],1))
            print(margins(d).round(2))

def finish(seed):
    seed=str(seed)
    dev,stress=[parse('oracle-'+x+'-1') for x in ('dev',seed)]
    ctrl=['nop','standalone_bypass','decoupled_or_static','strong_competent_baseline']
    strong=parse(ctrl[-1])
    bad=(strong['regime']>limits['worst']).sum(1)
    count=int(np.sum(bad>=2))
    assert count>=4 and (strong['pool']>limits['pool']).sum()>=2
    lines=[(home/'intro.md').read_text()]
    w=lines.append
    w('## Docker repeats and physical checks\n')
    w('| Suite | Run | Reward | Elapsed s | 600 s / elapsed | Peak MiB |\n|---|---:|---:|---:|---:|---:|')
    for suite in ('dev',seed,'71140153','9431824'):
        prev=None
        for i in [1,2]:
            res=parse(f'oracle-{suite}-{i}')
            assert res['reward']==1 and res['elapsed']<=120 and res['peak_bytes']<=3*2**30
            if prev is not None:
                assert np.array_equal(res['regime'],prev['regime'])
            prev=res
            s=res['elapsed'][0]
            w(f"| {suite} | {i} | 1.0 | {s:.3f} | {600/s:.2f} | {res['peak_bytes'][0]/2**20:.1f} |")
    w(f'\nDevelopment seed 435619, calibration stress seeds {seed} and 71140153 and held-out seed 9431824 each contain 384 new phantom and acquisition draws. Both runs per suite agree at printed full precision on all 72 regime results. All 384/384 calls per run passed the schema, finiteness and mixture constraints. All 6/6 pooled and 72/72 regime checks passed each time. These discrete checks admit zero failures.\n')
    w('## Continuous headroom\n')
    w('Headroom is 100 × (limit − RMSE) / limit. Worst uses the maximum of the 12 regime RMSEs for that axis. Values shown here are rounded for display.\n')
    w('| Lock | Metric | Limit | Dev | Margin % | Stress | Margin % |\n|---|---|---:|---:|---:|---:|---:|')
    for j,(key,lim) in enumerate([('pool','pool'),('max','worst')]):
        for i,n in enumerate(names):
            w(f"| {lim} | {n} | {limits[lim][i]} | {dev[key][i]:.7g} | {margins(dev)[j,i]:.2f} | {stress[key][i]:.7g} | {margins(stress)[j,i]:.2f} |")
    blind=parse('oracle-71140153-1')
    w('\n| Stress 71140153 | Metric | Limit | RMSE | Margin % |\n|---|---|---:|---:|---:|')
    for j,(key,lim) in enumerate([('pool','pool'),('max','worst')]):
        for i,n in enumerate(names):
            w(f"| {lim} | {n} | {limits[lim][i]} | {blind[key][i]:.7g} | {margins(blind)[j,i]:.2f} |")
    blind=parse('oracle-9431824-1')
    w('\n| Held-out 9431824 | Metric | Limit | RMSE | Margin % |\n|---|---|---:|---:|---:|')
    for j,(key,lim) in enumerate([('pool','pool'),('max','worst')]):
        for i,n in enumerate(names):
            w(f"| {lim} | {n} | {limits[lim][i]} | {blind[key][i]:.7g} | {margins(blind)[j,i]:.2f} |")
    w('\n## Wrong controls\n')
    w('| Control | Reward | Failed pooled axes | Regimes failing at least two ceilings |\n|---|---:|---:|---:|')
    for name in ctrl:
        d=parse(name)
        assert d['reward']==0
        if 'pool' in d:
            w(f"| {name} | 0.0 | {sum(d['pool']>limits['pool'])} | {sum((d['regime']>limits['worst']).sum(1)>=2)} |")
        else:
            w(f'| {name} | 0.0 | integration rejected | n/a |')
    w('\n| Control / group | Quiet | Strength | Cross-talk | Detail | Loss | Delay | Failed axes |\n|---|---:|---:|---:|---:|---:|---:|---:|')
    for name in ctrl[2:]:
        d=parse(name)
        w(f"| {name} pooled | {fmt(d['pool'])} | {sum(d['pool']>limits['pool'])} |")
    for j,row in enumerate(strong['regime']):
        w(f'| Strong {j} | {fmt(row)} | {bad[j]} |')
    w('\nPer-run logs retain the complete per-regime numbers, elapsed time and cgroup peaks for numerical submissions. The public file digest list is in PUBLIC-HANDOFF.md.')
    (home/'A-REPORT.md').write_text('\n'.join(lines)+'\n')
    spec=json.loads((home/'seed_spec.json').read_text())
    status=dict(status='ready_for_b',task_id=home.name,subdomain=spec['subdomain'],stack=spec['stack'],gpu_required=False,repo_url=spec['repo_url'],commit_sha=spec['head_sha'],real_system_mechanisms=['Four-mechanism complex relaxation and dispersion transfer','Heterogeneous ultrasound path integration','Joint material fraction imaging and latent array calibration','Independent spectral reprojection'],wrong_controls_failed=4,strong_baseline_failed_regimes=count)
    return status
