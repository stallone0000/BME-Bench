"""Validate private Docker evidence and regenerate the Role A handoff."""
import hashlib
import json
import re
from pathlib import Path

here = Path(__file__).resolve().parent
task = here.parents[1] / "tasks" / here.name
logs = here / "runs/repair"
seed = json.loads((here / "seed_spec.json").read_text())
fresh = int((here / "unseen.txt").read_text())
assert fresh not in (202619700, 118728063, 2705177770)
oracle = ['dev1', 'dev2', 'unseen1', 'unseen2']
strong = 'strong_competent_baseline'
controls = ['nop', 'standalone_bypass', 'decoupled_or_static', strong, 'strong_gravity_baseline']
names = ['Quiet', 'Active', 'Detail', 'Energy', 'Extent']
data = {}
timings = []
contract = (task/'environment/CONTRACT.md').read_text()


def read_log(job):
    log = (logs/job/'run.log').read_text()
    assert 'Interface OK' in log
    root = fresh if 'unseen' in job else 202619700
    assert f'base_seed = {root} +' in log
    for part in ['tests', 'solution']:
        for p in (task/part).glob('*'):
            if p.name == 'test.sh':
                continue
            raw = p.read_bytes()
            if p.name == 'regimes.py':
                raw = raw.replace(b'base_seed = 202619700 +', f'base_seed = {root} +'.encode())
            assert hashlib.sha256(raw).hexdigest() in log, (job, p)
    return log


for job in oracle + controls:
    d = data[job] = json.loads((logs/job/'results.json').read_text())
    reward = float((logs/job/'reward.txt').read_text())
    assert reward == float(job in oracle)
    log = read_log(job)
    wall = int(re.search(r'wall_ms (\d+)', log)[1])/1000
    peak = int(re.search(r'peak_bytes (\d+)', log)[1])/2**20
    assert peak < 3072 and (job not in oracle or wall < 120)
    timings.append(f'| {job} | {reward:.1f} | {wall:.3f} | {peak:.2f} | {600/wall:.2f}× |')
    if job in controls[:2]:
        assert d['summary']['aborted'] == 'integrity_failed'
        assert len(d['cases'][0]['details']['errors']) == 2
        continue
    for family in ['pooled_limits','regime_limits']:
        assert d[family]==data['dev1'][family]
    assert d['counts']['total'] == 69 and d['summary']['n_recordings'] == 24
    assert d['families']['calibration_physical_invariants']['pass'] == 24
    assert d['families']['resource_budget']['pass'] == 1
    if job in oracle:
        assert d['counts']['pass'] == 69
        repeat = next(c for c in d['cases'] if c['family']=='determinism_and_statelessness')
        assert max(repeat['details'].values()) == 0

for split in ('dev','unseen'):
    a,b = (data[split+str(i)] for i in (1,2))
    for key in ('pooled','regimes','families','counts'):
        assert a[key] == b[key]
    for x,y in zip(a['cases'], b['cases']):
        if x['family'] != 'resource_budget':
            assert {k:v for k,v in x['details'].items() if k!='elapsed_sec'} == {
                k:v for k,v in y['details'].items() if k!='elapsed_sec'}

suites = data['dev1'],data['unseen1']
keys = list(suites[0]['pooled'])
labels = dict(zip(keys,names))
axes = []
margins = []
for group in ('pooled','regime'):
    for i,key in enumerate(keys):
        cap = suites[0][group+'_limits'][key]
        assert all(d[group+'_limits'][key]==cap for d in suites)
        assert f"| {suites[0]['pooled_limits'][key]:.2f} | {suites[0]['regime_limits'][key]:.2f} |" in contract
        row = [f"{'Pooled' if group=='pooled' else 'Worst'} {names[i]}",f'{cap:.2f}']
        for d in suites:
            value = d['pooled'][key] if group=='pooled' else max(r['means'][key] for r in d['regimes'].values())
            margin = 100*(1-value/cap)
            print(row[0], value, margin)
            assert margin >= 15
            if group=='pooled' and i<4:
                margins.append(margin)
                assert 18 <= margin <= 24
            row.extend([f'{value:.6f}',f'{margin:.2f}%'])
        axes.append('| '+' | '.join(row)+' |')
assert len(margins) == 8


def extreme(d,k,fn=max):
    return fn(c['details'][k] for c in d['cases'] if k in c['details'])


physical = []
for k,title,cap in [('max_probe_mg','Signed pose error (mg)',4),
                    ('prefilter_mean_mg','Mean unfiltered error (mg)',10),
                    ('max_norm_y_g','Peak norm (g)',4)]:
    row = [title,f'≤ {cap}']
    for d in suites:
        x=extreme(d,k)
        row.append(f'{x:.6f} ({100*(1-x/cap):.2f}%)')
    physical.append('| '+' | '.join(row)+' |')
ranges = [f"[{extreme(d,'eig_min',min):.5f}, {extreme(d,'eig_max'):.5f}]" for d in suites]
assert all(extreme(d,'sym_err')==0 for d in suites)
physical += ['| Eigenvalues | [0.75, 1.25] | '+' | '.join(ranges)+' |',
             '| Maximum asymmetry | ≤ 1e−8 | 0 | 0 |',
             '| Integration and required edits | 2 | 2/2 | 2/2 |',
             '| Calibration and trace checks | 48 | 48/48 | 48/48 |',
             '| Regimes and pooled checks | 12 + 5 | 17/17 | 17/17 |',
             '| Repeat and resource checks | 2 | 2/2 | 2/2 |',
             '| Overall | Both runs | 69/69 twice | 69/69 twice |']

def values(xs):
    return ' | '.join(f'{x:.6f}' for x in xs)


rows = []
for job in controls:
    d = data[job]
    passed = d['counts']['pass']
    metrics = values(d['pooled'].values()) if 'pooled' in d else '— | — | — | — | —'
    failed = d['families'].get('regime_slas',{}).get('fail','entry')
    rows.append(f"| {job} | {passed}/{d['counts']['total']} | {metrics} | {failed} | 0.0 |")
regimes = []
n = 0
for name,r in data[strong]['regimes'].items():
    fails = [labels[k] for k in r['violations']]
    n += len(fails)>=2
    regimes.append(f"| {name} | {values(r['means'].values())} | {', '.join(fails) or 'none'} |")
assert n>=4 and data[strong]['families']['pooled_slas']['fail']>=2

bouts = []
for job in ['audit','audit_unseen']:
    log=read_log(job)
    counts = re.findall(r'^bouts \d+ \d+ (\d+) (\d+)$',log,re.M)
    assert len(counts)==24 and 'peak_bytes' in log
    bouts.append(' and '.join(str(sum(map(int,col))) for col in zip(*counts)))
lag_error = float(re.search(r'lag15_low_band_mg (\S+)',log)[1])
gain_error = float(re.search(r'masked_gain_max_abs_error (\S+)',log)[1])
audit = f"""Reference and reconstructed bout counts were {bouts[0]} in development and {bouts[1]} on the fresh suite. The fixed operators agreed with the independent implementation on all 96 traces. With a broadband input plus a 1.05 Hz line and pure lag 15, mean cancellation error was {lag_error:.6f} mg. Two fully masked 50 s gaps in a linear contact sweep from 0.15 to 2.35 produced maximum absolute interpolation error {gain_error:.3g}. The zero-input and no-anchor checks also passed."""
original = json.loads((logs/'original/results.json').read_text())
assert original['counts']['pass'] == 69 and original['pooled'] == suites[0]['pooled']
assert '0226e8b6029906401a66eb30a9a3dc29bfc23e7124e66ad3aa059118e3a7199b' in (logs/'original/run.log').read_text()
print(n, 'multi-axis failures')
print(audit)

for role, reward in [('nop',0.), ('oracle',1.)]:
    job = logs/'harbor'/('repair-'+role)
    stats = json.loads((job/'result.json').read_text())['stats']
    assert stats['n_completed_trials']==1 and stats['n_errored_trials']==0
    folder, = job.glob('*/verifier')
    assert float((folder/'reward.txt').read_text())==reward
    h = json.loads((folder/'results.json').read_text())
    if role=='oracle':
        assert h['counts']['pass']==69 and h['pooled']==suites[0]['pooled']
        assert h['summary']['wall_sec'] < 120
    else:
        assert h['summary']['aborted']=='integrity_failed'

interpret = f"""All four continuous pooled errors have {min(margins):.2f}% to {max(margins):.2f}% headroom across these two suites. Every pooled and worst-regime margin exceeds 15%. Development tick extent has {100*(1-suites[0]['pooled']['extent_pct']/suites[0]['pooled_limits']['extent_pct']):.2f}% headroom. Some secondary worst-regime margins on the fresh draw exceed 28%, especially RMS and extent. These are safeguards against a single poor regime. The same limits apply to both draws and remain unchanged after the fresh run. The strong competent control misses {n} regimes on at least two axes each and all five pooled ceilings."""
seeds = f"""Development uses base 202619700. An initial additional draw (2705177770) passed all checks but exposed inadequate worst-case margins in the contact regime. It became a regression test. Twelve robust iterations and separate 128/256-tick windows for active and quiet spectral filtering restored the margins on that draw (trial_multi_contact). The final independent base {fresh} was drawn after freezing the numerical implementation and ceilings. Only the generator base changes in a disposable container. All sensor, wrist, bed and sample streams change for each recording. The two executions per suite match exactly for every logged numerical measurement apart from timing and resource use. The worker also reproduced both arrays exactly in the post-suite check."""
harbor = f"""Native Harbor 0.28.0 jobs under runs/repair/harbor returned oracle reward 1.0 (69/69, {h['summary']['wall_sec']:.3f} s, {h['summary']['total_rss_mib']:.2f} MiB summed peak RSS) and nop reward 0.0 at integrity, with zero errored trials. Reproduce with harbor run -p ../../tasks/{here.name} -a oracle -n 1 --force-build --delete, then use -a nop for the starter."""
text = (here/'report-template.md').read_text()
for marker,value in dict(ID=here.name, AXES=axes, AUDIT=audit, PHYSICAL=physical, INTERPRET=interpret,
                         SEEDS=seeds, TIMING=timings, CONTROLS=rows, REGIMES=regimes, HARBOR=harbor).items():
    text = text.replace('@'+marker+'@','\n'.join(value) if isinstance(value,list) else value)
assert not re.search('@[A-Z]+@',text)
(here/'A-REPORT.md').write_text(text)
status={k:seed[k] for k in ('task_id','subdomain','stack','repo_url')}
status.update(status='ready_for_b',gpu_required=False,commit_sha=seed['head_sha'],
              real_system_mechanisms=['Thermal cross-axis unit-gravity calibration',
              'Irregular-clock motion reconstruction with 150 ms gravity-coupled bed response and smooth contact estimation',
              'Zero-phase bandpass, nocturnal movement grouping and local RMS measurement'],
              wrong_controls_failed=len(controls),strong_baseline_failed_regimes=n)
(here/'A-STATUS.json').write_text(json.dumps(status,indent=2)+'\n')
