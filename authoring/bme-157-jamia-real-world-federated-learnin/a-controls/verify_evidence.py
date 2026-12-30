"""Validate independent 47-case verifier receipts, costs and repeatability."""
import hashlib
import json
import re
from audit_files import audit, here, sha, task

out = here / 'repair-results'
positives = ('dev', 'repeat', 'unseen', 'unseen-repeat')
controls = ('nop', 'standalone_bypass', 'decoupled_or_static', 'strong_competent_baseline', 'r0_winner')


def load(name):
    base = out / name
    offset = int((base / 'offset.txt').read_text())
    for manifest, root in [('task.sha256',task), ('tests.sha256',task/'tests')]:
        for line in (base / manifest).read_text().splitlines():
            digest, path = line.split()
            content = (root / path).read_bytes()
            if path == 'independent_generator.py' and offset:
                content, count = re.subn(rb'^( +"seed": )([0-9]+),$', lambda m: m[1]+str(offset).encode()+b' + '+m[2]+b',', content, flags=re.M)
                assert count == 6
            assert digest == hashlib.sha256(content).hexdigest(), (name,path)
    d = json.loads((base / 'verifier/results.json').read_text())
    log = (base/'console.log').read_text()
    assert log.count('FINAL VERIFIER RESULT') == 1 and 'command not found' not in log
    assert float((base/'verifier/reward.txt').read_text()) == d['reward']
    assert d['reward'] == float(name in positives)
    assert all(c['id'] != 'verifier_crash' for c in d['cases'])
    peak = int((base/'peak_bytes.txt').read_text()) / 2**30
    assert 0 < peak <= 3
    assert d['diagnostics']['resources']['total_rss_gib'] <= 3
    if name in positives:
        assert d['counts']['pass'] == d['counts']['total'] == 47
        assert len(d['families']) == 8
        assert d['diagnostics']['resources']['elapsed_sec'] <= 120
        assert len(d['diagnostics']['reproducibility']) == 6
        assert all(r['mask_count']==34 and len(r['phase_sha256'])==6 for r in d['diagnostics']['reproducibility'].values())
    d.update(peak=peak,offset=offset)
    return d


def margins(run):
    return {axis: [100*(1-s[k]/s[k+'_limit']) for k in ('pooled','worst')]
            for axis,s in run['diagnostics']['sla_summary'].items()}


def verify():
    audit()
    data = {name:load(name) for name in positives+controls}
    assert data['dev']['offset'] == 0 and data['unseen']['offset'] > 0
    assert data['dev']['diagnostics']['reproducibility'] != data['unseen']['diagnostics']['reproducibility']
    for a,b in [('dev','repeat'),('unseen','unseen-repeat')]:
        assert data[a]['offset'] == data[b]['offset']
        for key in ['reproducibility','sla_summary']:
            assert data[a]['diagnostics'][key] == data[b]['diagnostics'][key]
        first = out / (a + '-first')
        assert (first / 'task.sha256').read_text().split()[0] == sha(task / 'solution/solve.sh')
        receipt = json.loads((first / 'verifier/results.json').read_text())
        assert receipt['reward'] == 1 and receipt['counts']['pass'] == 47
        assert data[a]['diagnostics']['reproducibility'] == receipt['diagnostics']['reproducibility']
        for axis, row in receipt['diagnostics']['sla_summary'].items():
            final = data[a]['diagnostics']['sla_summary'][axis]
            assert final['per_deployment'] == row['per_deployment']
            assert final['pooled_limit'] <= row['pooled_limit'] and final['worst_limit'] <= row['worst_limit']
        m = margins(data[a])
        assert len(m)==6 and min(map(min,m.values()))>=15, m
        assert max(map(max,m.values()))<=28, m
        assert sum(max(v)<=24 for v in m.values())>=4, m
    for run in controls:
        assert data[run]['offset'] == 0 and data[run]['counts']['fail'] > 0
        if run != 'nop':
            assert data[run]['counts']['total'] == 47
    strong = data['strong_competent_baseline']
    assert all(c['passed'] for c in strong['cases'] if c['family'] != 'quantitative_sla_matrix')
    violations = {}
    for axis,s in strong['diagnostics']['sla_summary'].items():
        for dep,value in s['per_deployment'].items():
            if value > s['worst_limit']:
                violations.setdefault(dep,[]).append(axis)
    assert sum(len(v)>=2 for v in violations.values())>=4
    assert sum('total_bytes_uploaded' in c['detail'] and not c['passed'] for c in data['standalone_bypass']['cases'])==6
    assert 'SMOKE OK' in (out/'smoke/console.log').read_text()
    assert 'permutation checks passed' in (out/'smoke/console.log').read_text()
    print('Docker matrix, independent metrics, hashes, controls and resources verified')
    return data, violations


if __name__ == '__main__':
    verify()
