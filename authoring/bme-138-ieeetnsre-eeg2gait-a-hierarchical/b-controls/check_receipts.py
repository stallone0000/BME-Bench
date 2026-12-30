"""Check the frozen verifier against the current native and offline receipts."""
from pathlib import Path
from datetime import datetime
from hashlib import sha256
import json
import math
import tomllib

base = Path(__file__).resolve().parent
task = base.parent.name
repo = base.parents[2]
jobs = repo / 'synth/b-verify-jobs'
root = repo / 'tasks' / task
budget = tomllib.loads((root / 'task.toml').read_text())['verifier']['timeout_sec']
assert budget == 600
for line in (base/'frozen.sha256').read_text().splitlines():
    digest, path = line.split()
    assert sha256((root/path).read_bytes()).hexdigest() == digest
assert 'timeout -s INT -k 3 600 python3' in (root/'tests/test.sh').read_text()
assert 'deadline' not in (root/'tests/judge.py').read_text()

def load(path):
    return json.loads(path.read_text())

checksums = set()
for name in ['oracle','nop','strong-competent-baseline','static','standalone-bypass','demod']:
    reward = float(name == 'oracle')
    if name in ('oracle','nop'):
        job = jobs / f'{task}-{name}'
        assert load(job/'lock.json')['harbor']['version'] == '0.28.0'
        assert load(job/'result.json')['stats']['n_errored_trials'] == 0
        folder, = job.glob('*/verifier')
        trial = load(folder.parent/'result.json')
        checksums.add(trial['task_checksum'])
        assert trial['exception_info'] is None and trial['reward_valid']
        assert trial['config']['agent']['name'] == name
        assert trial['verifier_result']['rewards']['reward'] == reward
        start,end = [datetime.fromisoformat(trial['verifier'][k]) for k in ('started_at','finished_at')]
        elapsed = (end-start).total_seconds()
        print(name,trial['trial_name'],elapsed,trial['task_checksum'])
        if reward:
            assert 4*elapsed <= budget
    else:
        folder = base/name/'log'
    assert (folder/'reward.txt').read_text().strip() == str(reward)
    result = load(folder/'results.json')
    rows = result['cases']
    assert len(rows) == 64 and result['families'] == {r['name']: r['pass'] for r in rows}
    assert all(r['pass'] for r in rows[:3])
    assert all(r['peak_kib'] <= 3*1024**2 for r in rows[1:3])
    for row in rows[3:51]:
        assert row['pass'] == all(v<=cap for v,cap in zip(row['maxima'],[1.6,5,95,700],strict=True))
    margins = []
    for i,row in enumerate(rows[51:]):
        subset = rows[3+i*4:7+i*4] if i<12 else rows[51:63]
        caps = [.507,.1,.37,6.65,4.25] if i<12 else [.4,.0785,.298,5.34,3.57]
        assert row['ceilings'] == caps
        values = [sum(r['errors'][k] for r in subset)/len(subset) for k in ['mm','uV','deg','deg_s','waveform']]
        assert all(math.isclose(a,b,abs_tol=1e-12) for a,b in zip(values,row['errors'].values(),strict=True))
        assert row['pass'] == all(a<=b for a,b in zip(values,caps))
        margins.extend(1-a/b for a,b in zip(values,caps))
    passed = sum(r['pass'] for r in rows)
    assert result['counts'] == {'total':64,'pass':passed,'fail':64-passed}
    assert (passed==64) == bool(reward)
    if reward:
        assert min(margins) >= .15
    else:
        assert sum(not r['pass'] for r in rows[51:63]) >= 2
    print(name,passed,64-passed, reward, min(margins),[r['peak_kib'] for r in rows[1:3]])
assert len(checksums)==1
for probe in ['crash','shape','dtype','nan','tamper','timeout']:
    folder = base/'invalid'/probe/'log'
    assert (folder/'reward.txt').read_text().strip() == '0.0'
    assert load(folder/'results.json')['counts']['fail'] == 1
print('All checks passed')
