"""Reject incomplete Harbor receipts even if the binary reward looks correct."""
from datetime import datetime
from pathlib import Path
from math import isclose, sqrt
import json

here = Path(__file__).resolve().parent
jobs = here.parents[2] / 'synth/b-verify-jobs'
keys = 'waveform miss false_discovery overlap_miss time event_set'.split()
single = (.170, .124, .040, .188, .650, .133)
pooled = (.130, .0595, .0165, .093, .540, .0745)


def load(path):
    return json.loads(path.read_text())


def check(name, reward):
    job = jobs / (here.parent.name + '-' + name)
    assert load(job/'lock.json')['harbor']['version'] == '0.28.0'
    stats = load(job/'result.json')['stats']
    assert stats['n_completed_trials'] == 1 and stats['n_errored_trials'] == 0
    result, = job.glob('*/result.json')
    trial = load(result)
    assert trial['exception_info'] is None and trial['reward_valid']
    assert trial['agent_info']['name'] == name
    assert trial['verifier_environment_mode'] == 'shared'
    assert trial['verifier_result']['rewards']['reward'] == reward
    folder = result.parent/'verifier'
    assert (folder/'reward.txt').read_text().strip() == str(reward)
    start, end = (datetime.fromisoformat(trial['verifier'][k].replace('Z','+00:00'))
                  for k in ('started_at','finished_at'))
    seconds = (end-start).total_seconds()
    assert seconds * 4 <= 600
    data = load(folder/'results.json')
    assert data['peak_kib'] <= 3 * 1024**2
    assert data['counts'] == {'total':13, 'pass':13*reward, 'fail':13*(1-reward)}
    rows = data['cases']
    assert len(rows) == 13 and rows[-1]['family'] == 'pooled'
    assert len({r['family'] for r in rows[:-1]}) == 6
    totals = list(map(sum, zip(*(r['sums'] for r in rows[:-1]))))
    assert totals[:6] == rows[-1]['sums'][:6]
    assert all(isclose(totals[i], rows[-1]['sums'][i], rel_tol=1e-15) for i in (6,7))
    assert totals[0] == 4440 and totals[3] == 1211
    margins = []
    for i, row in enumerate(rows):
        assert row['id'] == i and row['ok'] == bool(reward)
        g,p,m,b,h,d,e,q = row['sums']
        assert g > 0 and b > 0 and q > 0
        values = [sqrt(e/q), 1-m/g, 1-m/p if p else 1,
                  1-h/b, d/m if m else 7, 1-m/(g+p-m)]
        limits = single if i < 12 else pooled
        for k, v, limit in zip(keys, values, limits):
            assert isclose(row['metrics'][k], v, abs_tol=1e-14)
            margins.append((1-v/limit,i,k))
        if not reward:
            assert p == m == h == d == 0 and e == q and row['failed'] == keys
    if reward:
        assert min(margins)[0] >= .15
        print('Minimum margin', min(margins))
    print(result.parent.name, name, reward, seconds, data['peak_kib'], totals)
    return rows


oracle = check('oracle', 1.0)
nop = check('nop', 0.0)
assert nop == load(here/'nop.json')['cases']
for a, b in zip(oracle, nop):
    assert a['family'] == b['family']
    assert all(a['sums'][i] == b['sums'][i] for i in (0, 3, 7))
