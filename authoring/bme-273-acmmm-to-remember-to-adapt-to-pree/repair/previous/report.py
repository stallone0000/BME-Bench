"""Generate private tables from whole Docker runs, including all failed controls."""
import ast
import json
from pathlib import Path

a = Path(__file__).resolve().parent
task = a.parents[1] / 'tasks' / a.name
logs = a / 'repair'
controls = ['nop', 'standalone_bypass', 'decoupled_or_static', 'spectral_gevd', 'strong_competent_baseline']
oracles = ['dev1', 'dev2', 'holdback1', 'holdback2', 'blind1', 'blind2', 'confirmation1', 'confirmation2']


def read(name):
    return json.loads((logs / (name + '.json')).read_text())


def limits(path):
    items = {s.targets[0].id: ast.literal_eval(s.value) for s in ast.parse(path.read_text()).body
             if isinstance(s, ast.Assign) and s.targets[0].id.endswith('_CEILINGS')}
    return items['POOLED_CEILINGS'], items['REGIME_CEILINGS']


pool, cap = limits(task / 'tests/phantom.py')
old_pool, old_cap = limits(logs / 'original_phantom.py')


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
    text += '\n\nDevelopment uses base 741900 and probe 918273. Pilot and independent stress seeds (suite, probe) are '
    text += ' and '.join('(' + ', '.join((logs / d / 'seed').read_text().split()) + ')' for d in ['pilot','confirmation']) + '.'
    text += '\n\nHeadroom is 100 × (ceiling − loss) / ceiling. Worst denotes the largest of 12 regime values on that axis. Comparisons precede rounding.'
    rows = []
    for i, (axis, limit) in enumerate([*pool.items(), *cap.items()]):
        rows.append(['Pooled' if i < 5 else 'Worst', axis, [*old_pool.values(), *old_cap.values()][i], limit,
                     *[v for n in ['dev1','holdback1','blind1','confirmation1'] for v in (f'{scores(n)[i]:.7f}', f'{margins(n)[i]:.2f}%')]])
    text += table('Continuous losses', ['Scope','Axis','Original cap','Final cap','Dev','Margin','Holdback','Margin','Blind','Margin','Confirmation','Margin'], rows)
    sensitivity = [[label, *[f'{m:.2f}%' for m in margins(n)]]
                   for n, label in [('adaptive/stress','Jammer regression'), ('adaptive/validation','Spectrum calibration'), ('adaptive/unseen','Drift calibration'),
                                    ('fresh1','Unstratified draw')]]
    text += table('Sampling sensitivity at the final ceilings', ['Draw', *pool, *['Max '+k for k in cap]], sensitivity)
    runs = []
    for n in ['frozen','fresh1','fresh2', *oracles]:
        r = read(n)
        m = r['metrics']
        runs.append([n, r['reward'], f"{r['counts']['pass']}/22",
                     sum(v['guard_failures'] for v in m['regimes'].values()),
                     r['elapsed_sec'], m['memory_mib']['total_peak_mib'], round(r['container_peak_bytes']/2**20, 1)])
    text += table('Execution checks', ['Run','Reward','Passed','Guard failures / 2304','Verifier s','RSS MiB','Cgroup peak MiB'], runs)
    text += '\n\nFrozen uses the original independent verifier. The fresh rows measure the additional unstratified draw on the final solver. Development, unstratified, holdback, blind and confirmation suites each reproduced the full-precision loss vectors for every regime and the pool across two runs. Each passed both source hashes, worker startup, isolation, finite output, memory and gain checks. The 600 s timeout is %.1f times the longest final verification.' % (600/max(read(n)['elapsed_sec'] for n in oracles+['fresh1','fresh2','frozen']))
    checks=[]
    for n in ['dev', 'holdback', 'blind', 'confirmation']:
        data = read(n+'-check').values()
        checks.append([n, sum(d['pairs'] for d in data), sum(d['updates'] for d in data),
                       round(max(d['max_norm'] for d in data),6), round(min(d['gain_min'] for d in data),6),
                       round(max(d['gain_max'] for d in data),6)])
    text += table('Installed trainer regression', ['Suite','Correct assignments','Active corrections','Max norm ≤2','Min gain ≥0.2','Max gain ≤1.8'],checks)
    text += """

## Baseline design

Private controls in a-controls/ include the untouched starter, an independent chrominance rate extractor with no hooks, a static loaded minimum-variance beam, and a generalized eigenbeam with a high-frequency noise estimate and candidate ranking. The last control, strong_competent_baseline, uses the full repaired factor analysis, spatial change detector, history-weighted harmonic exclusion, beamforming, power correction and student compensation. It retains only the current camera history and resets at a detected switch. This isolates the value of keeping inactive camera histories. No control modifies the scoring engine."""
    rows = []
    for n in controls:
        r = read(n)
        fails = failures(n)
        rows.append([n, r['reward'], f"{r['counts']['pass']}/22",
                     *([f'{v:.7f}' for v in r['metrics']['pooled'].values()] or ['—']*5),
                     sum(len(v)>=2 for v in fails.values()) if fails else '—'])
    text += table('Control results', ['Control','Reward','Passed','Gain','Light','Motion','Noise','Spectrum','Regimes over ≥2 caps'], rows)
    text += '\n\nDashes indicate that no proposal reached the grader. The regime count includes only numerical ceilings, excluding guard violations.'
    n = 'strong_competent_baseline'
    text += table('Strong control by regime', ['Regime', *cap,'Caps exceeded'],
                  [[rid.split('_')[0], *[f'{d[k]:.7f}' for k in cap], ', '.join(failures(n)[rid]) or '—']
                   for rid, d in read(n)['metrics']['regimes'].items()])
    text += '\n\nRun ./gate and ./regress here, followed by audit.py with the Harbor interpreter and finish.py. Logs are in repair/. Remove the named development image after verification. No frontier model trial was run.\n'
    (a/'A-REPORT.md').write_text(text)


if __name__ == '__main__':
    main()
