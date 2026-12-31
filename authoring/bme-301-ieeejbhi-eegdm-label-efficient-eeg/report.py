"""Validate full-precision receipts, then generate the private repair handoff."""
from pathlib import Path
from statistics import mean
from hashlib import sha256
import json, math

a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
r=a/'runs/repair'
seed=json.loads((a/'seed_spec.json').read_text())
labels=['lost_deflection','extraneous_voltage','slope','slow_component','weak_activity','weak_loss']
rows=[s.split('|') for s in (t/'environment/CONTRACT.md').read_text().splitlines()
      if s.startswith('| ') and 'N(' in s]
titles=[row[1].strip() for row in rows]
limits, caps=([float(row[j]) for row in rows] for j in (3,4))
assert len(rows)==len(labels)
def failed(values,bounds):
    return [k for k,x,b in zip(labels,values,bounds,strict=True) if x>b]
def pct(x,limit):
    return 100*(1-x/limit)
def fmt(xs):
    return ' | '.join(f'{x:.6f}' for x in xs)
def names(xs):
    return ', '.join(xs) or 'none'

class Run:
    def __init__(self, name):
        self.name=name
        self.path=r/(name+'.json')
        raw=json.loads(self.path.read_text())
        self.cases=raw['cases']
        self.counts=raw['counts']
        self.sec=raw['elapsed_sec']
        self.peak=int((r/(name+'.log')).read_text().splitlines()[-1])/2**30
        assert self.peak<3 and self.sec<=1170
        self.reward=raw['reward']
        assert self.reward==float(all(c['status']=='pass' for c in self.cases))
        self.data={}
        self.other=[]
        self.resource={}
        for c in self.cases:
            if c['id'].startswith('regime_'):
                d=c['details']
                assert d['n_weak_epochs']>=48 and d['n_inactive_epochs']==16
                v=[d['metrics'][k] for k in labels]
                assert all(math.isfinite(x) and x>=0 for x in v)
                self.data[c['family']]=v
            elif c['id']=='resource_budget':
                assert c['status']=='pass'
                self.resource=c['details']
            elif not c['id'].startswith('mean_') and c['status']=='fail':
                self.other.append(c['id'])
        if not self.data:
            assert name in ('nop','standalone_bypass') and self.reward==0
            assert 'interface_b1_probe' in self.other
            return
        assert len(self.data)==12 and self.resource and len(self.cases)==29
        self.means=[mean(xs) for xs in zip(*self.data.values())]
        self.worst=[max(xs) for xs in zip(*self.data.values())]
        self.headroom=[pct(x,b) for x,b in zip(self.means+self.worst,limits+caps)]
        self.mean_failed=failed(self.means,limits)
        self.reg_failed=[failed(v,caps) for v in self.data.values()]
        self.nfail=sum(bool(x) for x in self.reg_failed)
        self.pairs=sum(len(x)>=2 for x in self.reg_failed)
        self.passed=29-len(self.other)-self.nfail-len(self.mean_failed)
        assert self.reward==float(self.passed==29)
        for c in self.cases:
            if c['id'].startswith('mean_'):
                i=labels.index(c['id'][5:])
                assert abs(c['details']['mean']-self.means[i])<1e-12
                if name!='r0': assert c['details']['ceiling']==limits[i]
            if name!='r0' and c['id'].startswith('regime_'):
                assert c['details']['ceilings']==dict(zip(labels,caps))
        if name!='r0': assert self.passed==self.counts['pass']

    def table(self):
        s='| Regime | Lost | Extra | Slope | Slow | Weak | Weak loss | Over cap |\n|---|---:|---:|---:|---:|---:|---:|---|\n'
        for (regime,row),bad in zip(self.data.items(),self.reg_failed):
            s+=f'| {regime} | {fmt(row)} | {names(bad)} |\n'
        return s+f'| Mean | {fmt(self.means)} | {names(self.mean_failed)} |\n'

oracles=[Run(k) for k in ('dev1','dev2','fresh1','fresh2')]
for run in oracles:
    print(run.name,run.sec,*[round(x,2) for x in run.headroom])
    assert run.reward==1 and run.sec<=120
    assert all(15<=x<=24 for x in run.headroom[:6])
    assert min(run.headroom)>=15 and max(run.headroom)<=28
    assert all(15<=min(x,y)<=24 for x,y in zip(run.headroom[:6],run.headroom[6:]))
for u,v in (oracles[:2],oracles[2:]):
    assert u.data==v.data and u.resource['prediction_sha256']==v.resource['prediction_sha256']
assert oracles[0].resource['prediction_sha256']!=oracles[2].resource['prediction_sha256']
controls=[Run(k) for k in ('nop','standalone_bypass','decoupled_or_static','calibration_only','strong_competent_baseline','single_event')]
replay=Run('round0' if (r/'round0.json').exists() else 'r0')
controls.append(replay)
for run in controls:
    assert run.reward==0
    if run.data: print(run.name,run.mean_failed,run.nfail,run.pairs)
strong=controls[4]
assert strong.pairs>=4 and len(strong.mean_failed)>=2 and not strong.other
assert not replay.other and replay.mean_failed and replay.nfail
assert 'interface OK' in (r/'checks.log').read_text()
eq=(r/'equivalence.log').read_text()
assert 'maximum absolute error 0.0' in eq and 'max error 0.0' in eq
s=(a/'architecture.md').read_text()
s+=f"""
Final build `{(r/'build.log').read_text().strip()}`. Reference SHA-256 `{sha256((t/'solution/solve.sh').read_bytes()).hexdigest()}`. The development salt is 20260301. Calibration also used 70001337. The fresh salt {(r/'fresh.seed').read_text().strip()} was drawn after fixing the solver and thresholds. Headroom is 100 × (1 − observation / ceiling). A maximum is the largest ratio in the column across all twelve regimes. For each axis the binding reserve is the smaller of the mean and worst-regime reserves. Voltage, slew, time and memory are hard guards.

## Determinism and resources

| Run | Checks | Reward | Seconds | Time factor | Peak RSS MiB | Cgroup GiB | Prediction SHA-256 |
|---|---:|---:|---:|---:|---:|---:|---|
"""
for u in oracles:
    z=u.resource
    s+=f"| {u.name} | {u.passed}/29 | {u.reward} | {u.sec:.3f} | {1170/u.sec:.2f}× | {z['peak_rss_mib']} | {u.peak:.3f} | `{z['prediction_sha256']}` |\n"
for u,title in zip(oracles[::2],('Development','Fresh subjects')):
    s+=f'\n## {title}\n\n| Error | Mean | Limit | Reserve | Maximum | Cap | Reserve |\n|---|---:|---:|---:|---:|---:|---:|\n'
    for k,x,b,y,c in zip(titles,u.means,limits,u.worst,caps):
        s+=f'| {k} | {x:.6f} | {b:.3f} | {pct(x,b):.2f}% | {y:.6f} | {c:.3f} | {pct(y,c):.2f}% |\n'
    z=u.resource
    s+=f"""
Across all six axes the binding reserve ranges from {min(map(min,zip(u.headroom[:6],u.headroom[6:]))):.2f}% to {max(map(min,zip(u.headroom[:6],u.headroom[6:]))):.2f}%. All 96 scored calls and the interface, integrity and sensitivity probes passed. The scored maximum voltage was {z['max_abs_uv']} µV of 130 ({pct(z['max_abs_uv'],130):.2f}% reserve). Maximum slew was {z['max_abs_diff_uv']} µV/sample of 65 ({pct(z['max_abs_diff_uv'],65):.2f}% reserve).

"""+u.table()
s+="""
The fresh mean limits bind first on every axis. Three secondary guards exceed 24% headroom on this draw (lost deflection, extraneous voltage and weak activity). The largest such reserve is 25.59%. The ceilings were kept fixed after the draw.

## Negative controls

The untouched starter raises at the extension point. The standalone voltage inverse never hooks into the supplied reducer and leaves an unauthorized file. The static control probes only the first layer and interpolates a nominal spatial inverse. The calibration-only control implements both calls with a uniform-time prior that cannot distinguish token inputs. The competent control uses every layer, ridge inversion, spectral attenuation, contact reliability, ocular separation, four Huber spatial updates, temporal whitening and nine dilation levels at four phases. The single-event control is the previous full oracle with explicit pulse estimation and slow-wave fitting. It lacks the new overlapping-event refit.

The round-zero control reconstructs the actual solver edits at trajectory indices 11, 17, 21, 43, 52, 56, 60, 71, 75, 82, 92 and 102. Its installation checks the intermediate 492-line decoder. It uses iterative latent inversion with L-BFGS, spatial noise precision, recurring map estimation, contact restoration and covariance-weighted morphology pursuit. It receives the same inputs as all other controls.
"""
if replay.name=='r0':
    s+="""
The replay started before final limit selection, using the revised generation and scoring code, two PyTorch threads, and the longer watchdog. Its initial raw receipt is r0.json. The image's public scoring documentation was subsequently updated and the verifier's default PyTorch thread count reduced. The table below re-evaluates the twelve full-precision metric vectors against the published limits. Neither the acquired signals nor the replay implementation changed. This is a rescoring of a completed Docker run. It is separate from a new blind Harbor trial.
"""
s+="""
| Control | Checks passed | Failed means | Regimes failed | At least two failed axes | Seconds | Reward |
|---|---:|---|---:|---:|---:|---:|
"""
for u in controls:
    if u.data:
        s+=f'| {u.name} | {u.passed}/29 | {names(u.mean_failed)} | {u.nfail}/12 | {u.pairs}/12 | {u.sec:.3f} | {u.reward} |\n'
    else:
        s+=f"| {u.name} | {u.counts['pass']}/6 | Interface stop | — | — | {u.sec:.3f} | {u.reward} |\n"
s+='\n### Control means\n\n| Control | Lost | Extra | Slope | Slow | Weak | Weak loss |\n|---|---:|---:|---:|---:|---:|---:|\n'
for u in controls:
    if u.data: s+=f'| {u.name} | {fmt(u.means)} |\n'
for u in (strong,replay):
    s+=f'\n### {u.name}\n\n'+u.table()
s+=f"""
All results above are engineering measurements on deterministic synthetic subjects. The prior submission finished within budget and exceeded biomedical limits. This demonstrates a reconstruction failure on the new distribution. A future agent may choose a different approach. Role B should independently repeat the controls and oracle using the revised six-axis contract and the expanded clock budget before a new gate.
"""
(a/'A-REPORT.md').write_text(s)
status=dict(status='ready_for_b',task_id=a.name,subdomain=seed['subdomain'],stack=seed['stack'],
            gpu_required=False,repo_url=seed['repo_url'],commit_sha=seed['head_sha'],
            real_system_mechanisms=[
                'channel-conditioned bidirectional diagonal state-space diffusion encoder',
                'gate mean and sample deviation pooling with contact reliability estimation',
                'nonlinear latent inversion and multilead interference separation',
                'phase-resolved reconstruction and coupled refitting of overlapping discharges'],
            wrong_controls_failed=len(controls),strong_baseline_failed_regimes=strong.nfail,
            strong_baseline_multi_axis_regimes=strong.pairs,
            round0_failed_means=replay.mean_failed,round0_failed_regimes=replay.nfail,
            oracle_rewards=[u.reward for u in oracles],
            fresh_mean_headroom_pct=dict(zip(labels,[round(v,3) for v in oracles[2].headroom[:6]])))
(a/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
