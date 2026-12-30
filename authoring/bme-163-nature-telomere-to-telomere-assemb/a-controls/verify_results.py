"""Recheck the published locks directly from the saved control and oracle logs."""
import ast
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASK = HERE.parents[2] / 'tasks' / HERE.parent.name
OUTPUT = HERE / 'repair-results'
contract = (TASK/'environment/CONTRACT.md').read_text()
limits = {}
for stmt in ast.parse((TASK/'tests/eval_metrics.py').read_text()).body:
    if isinstance(stmt, ast.Assign) and stmt.targets[0].id in ('LOCK1_THRESHOLDS','LOCK2_CEILINGS'):
        limits.update(ast.literal_eval(stmt.value))
assert len(limits) == 14
for key,(op, val) in limits.items():
    row = next(line for line in contract.splitlines() if line.startswith('| `'+key+'` |'))
    sign, number = re.search(r'([<>]=) ([.0-9]+)', row).groups()
    assert (sign == '<=') == (op=='le') and float(number) == val, row


def load(label):
    f = OUTPUT/label/'results.json'
    return json.loads(f.read_text())


def score(values):
    return {k for k,x in values.items() if k in limits and
            (x > limits[k][1] if limits[k][0]=='le' else x < limits[k][1])}


def headroom(k,v):
    op, t = limits[k]
    if k.endswith(('base_recall','split_exact')):
        return 'pass' if v >= t else 'fail'
    return f'{100*((t-v)/t if op=="le" else (v-t)/(1-t)):.2f}%'


def private_rates(rows):
    """Use raw integer counts for the same precision as the public locks."""
    def rates(samples):
        def count(key):
            return sum(row['counts'][key] for row in samples)
        indels = count('ins') + count('del')
        tp = 2 * count('tp')
        return {
            'err_per_10kbp': round(10000*(indels + count('mm')) / count('ref_bp'), 4),
            'indel_per_10kbp': round(10000*indels / count('ref_bp'), 4),
            'hap_site_err': round(count('var_err') / max(1,count('var_checked')), 6),
            'switch_err': round(count('switches') / max(1,count('adj_pairs')), 6),
            'info_f1': round(tp / max(1,tp + count('fp') + count('fn')), 6),
            'base_recall': round(count('ref_bp') / count('exp_ref_bp'), 6),
            'split_exact': round(count('split_ok') / count('split_n'), 6),
        }
    by_regime = [rates([row]) for row in rows]
    worst = {}
    for k in limits:
        if k.startswith(('max_', 'min_')):
            op = max if k.startswith('max_') else min
            worst[k] = op(m[k[4:]] for m in by_regime)
    return rates(rows), worst


def check_pair(a,b):
    x,y = load(a),load(b)
    if 'regimes' in x:
        assert x['regimes']==y['regimes'] and len(x['regimes'])==14
        for res in (x,y):
            assert res['gpu_verified'] and res['rust_probe_ok'] and res['n_crashed']==0
            assert 0 < res['peak_vram_mb'] <= 2048
        pooled, worst = private_rates(x['regimes'])
    else:
        assert x['reward']==y['reward']==1
        assert x['counts']['pass']==y['counts']['pass']==23
        assert [c.get('metrics') for c in x['cases']]==[c.get('metrics') for c in y['cases']]
        pooled, worst = x['pooled_metrics'],x['worst_metrics']
    for label in (a,b):
        peak = int((OUTPUT/label/'memory.peak').read_text())/2**20
        assert peak <= 3072, (label,peak)
    assert not score(pooled) and not score(worst), (a,score(pooled),score(worst))
    vals = {**pooled, **worst}
    for k,v in vals.items():
        if not k.endswith(('base_recall','split_exact')):
            assert float(headroom(k,v).rstrip('%')) >= 15, (a,k,v)
    print(a,', '.join(f'{k} {v} ({headroom(k,v)})' for k,v in vals.items()))
    return vals


def check_control(name):
    r = load(name)
    assert r['reward']==0 and r['counts']['total']==23
    fails = []
    for c in r['cases']:
        if not c['id'].startswith('R'):
            continue
        m = c['metrics']
        bad = not c['pass']
        if m:
            worst = {k:m[k[4:]] for k in limits if k.startswith(('max_', 'min_')) and m[k[4:]] is not None}
            bad = bool(score(worst)) or (m["info_f1"] is None and m.get("fp_per_10kbp", 0) > 2)
        if bad:
            fails.append(c['id'][:3])
    print(name,score(r['pooled_metrics']),fails)
    return fails


if __name__=='__main__':
    import sys
    for pair in sys.argv[1:]:
        if ',' in pair:
            check_pair(*pair.split(','))
        else:
            check_control(pair)
