"""Generate private tables from whole Docker runs, including all failed controls."""
import ast
import json
from pathlib import Path

a = Path(__file__).resolve().parent
task = a.parents[1] / 'tasks' / a.name
logs = a / 'repair'
controls = ['nop', 'standalone_bypass', 'decoupled_or_static', 'spectral_gevd',
            'strong_competent_baseline', 'multisetup_gls']
oracles = ['final-dev1', 'final-dev2', 'prospective1', 'prospective2']


def read(name):
    return json.loads((logs / (name + '.json')).read_text())


def limits(path):
    items = {s.targets[0].id: ast.literal_eval(s.value) for s in ast.parse(path.read_text()).body
             if isinstance(s, ast.Assign) and s.targets[0].id.endswith('_CEILINGS')}
    return items['POOLED_CEILINGS'], items['REGIME_CEILINGS']


pool, cap = limits(task / 'tests/phantom.py')
old_pool, old_cap = limits(logs / 'previous/phantom.py')


def scores(name):
    m = read(name)['metrics']
    return [m['pooled'][k] for k in pool] + [max(v[k] for v in m['regimes'].values()) for k in cap]


def margins(name):
    return [100 * (1 - value / limit) for value, limit in
            zip(scores(name), [*pool.values(), *cap.values()], strict=True)]


def failures(name):
    return {r: [k for k in cap if row[k] > cap[k]]
            for r, row in read(name)['metrics']['regimes'].items()}


def table(title, headers, rows):
    return '\n\n## ' + title + '\n\n' + '\n'.join(
        '| ' + ' | '.join(map(str, row)) + ' |' for row in [headers, ['---'] * len(headers), *rows])


def main():
    text = (a / 'architecture.md').read_text().strip()
    text += table('Suite seeds', ['Role', 'Directory', 'Suite', 'Isolation probe'],
                  [['Development', 'tests', 741900, 918273]] + [
                      [role, name, *(logs / name / 'seed').read_text().split()]
                      for role, name in [('Calibration 1', 'independent'), ('Calibration 2', 'release'),
                                         ('Final unseen', 'prospective')]])
    text += '\n\nMargin is 100 × (1 − loss / ceiling). Worst uses the largest of the 12 regime means on each axis. Values are rounded only for display.'
    rows = []
    for i, (axis, limit) in enumerate([*pool.items(), *cap.items()]):
        row = ['Pooled' if i < 5 else 'Worst', axis, [*old_pool.values(), *old_cap.values()][i], limit]
        for n in oracles[::2]:
            regimes = read(n)['metrics']['regimes']
            worst = max(regimes, key=lambda rid: regimes[rid][axis])[:3] if i >= 5 else 'All'
            row.extend([worst, f'{scores(n)[i]:.8f}', f'{margins(n)[i]:.2f}%'])
        rows.append(row)
    text += table('Continuous losses', ['Scope','Axis','Previous','Final','Regime','Dev','Margin',
                                         'Regime','Unseen','Margin'], rows)
    runs = []
    for n in oracles:
        r = read(n)
        m = r['metrics']
        runs.append([n, r['reward'], f"{r['counts']['pass']}/22",
                     sum(v['guard_failures'] for v in m['regimes'].values()),
                     r['elapsed_sec'], m['memory_mib']['total_peak_mib'], round(r['container_peak_bytes']/2**20, 1)])
    text += table('Docker verification', ['Run','Reward','Passed','Guard failures / 2304','Verifier s',
                                         'Peak RSS MiB','Cgroup peak MiB'], runs)
    text += f"""

Both suites reproduced all pooled and per-regime metrics exactly in separate containers. Each run passed two source integrity checks, worker startup, stream replay, 12 regime checks, five pooled checks and the memory check. The 600 s timeout is {600/max(read(n)['elapsed_sec'] for n in oracles):.1f} times the slowest verification. A hard guard permits zero violations. The memory cap is 3072 MiB."""
    checks=[]
    for n in ['dev', 'prospective']:
        data = read(n+'-check').values()
        checks.append([n, sum(d['pairs'] for d in data), sum(d['updates'] for d in data),
                       round(max(d['max_norm'] for d in data),6), round(min(d['gain_min'] for d in data),6),
                       round(max(d['gain_max'] for d in data),6)])
    text += table('Installed trainer regression', ['Suite','Correct assignments','Active corrections',
                                                   'Max norm ≤2','Min gain ≥0.2','Max gain ≤1.8'],checks)
    for n in oracles[::2]:
        text += table('Regime means for '+n, ['Regime','Gain', *cap, 'Guard failures'],
                      [[rid, *[f'{v[k]:.7f}' for k in ('gain', *cap)], v['guard_failures']]
                       for rid,v in read(n)['metrics']['regimes'].items()])
    text += """

## Controls

The untouched starter and the standalone chrominance rate extractor leave the required callbacks unimplemented. A static loaded minimum-variance head uses one clip. The spectral eigenbeam uses a high-frequency noise estimate and ranks candidate directions. The strong change-point estimator shares the full spatial and spectral inference, drift adjustment and student compensation of the reference. It tracks one active camera, resetting when the optical setup changes. The additional multi-setup generalized least-squares control is the full independent implementation from Role B. It includes factor analysis, pulse notching, rank-four transfer updates and three iterations of trainer compensation. No control alters the fixed engine."""
    rows = []
    for name in controls:
        n = 'final-'+name
        r = read(n)
        fails = failures(n)
        pm = r['metrics']['pooled']
        rows.append([name, r['reward'], f"{r['counts']['pass']}/22",
                     *([f'{pm[k]:.7f}' for k in pool] if pm else ['—']*5),
                     sum(len(v)>=2 for v in fails.values()) if fails else '—'])
    text += table('Control results', ['Control','Reward','Passed',*pool,'Regimes over ≥2 caps'], rows)
    text += '\n\nDashes indicate no proposal reached the grader. The count includes only numerical ceilings.'
    n = 'final-strong_competent_baseline'
    text += table('Strong control by regime', ['Regime', *cap,'Caps exceeded'],
                  [[rid.split('_')[0], *[f'{d[k]:.7f}' for k in cap], ', '.join(failures(n)[rid]) or '—']
                   for rid, d in read(n)['metrics']['regimes'].items()])
    text += '\n\nRun ./gate with the Harbor environment active to reproduce the checks. Raw JSON files are in repair/. The previous A report and configuration are in repair/previous/. No new native Harbor agent trial or frontier model trial was run in this pass.\n'
    (a/'A-REPORT.md').write_text(text)
