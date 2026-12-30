import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, '/tests')
import motion
from phantoms import generate, regimes

AXES = ('cold', 'hot', 'burden', 'seconds')
SOURCE = Path('/workspace/trajectory.py')
PREFIX = Path('/tests/motion.py').read_bytes()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def replay(case, plan):
    groups = case['windows']
    require(type(plan) is dict and set(plan) == {'choice', 'trim', 'speed'}
            and len(json.dumps(plan)) <= 32768, 'schema')
    for v in plan.values():
        require(type(v) is list and all(type(x) is int for x in v), 'integer list')
    choices, trims, speeds = (plan[k] for k in ('choice', 'trim', 'speed'))
    require(len(choices) == len(groups), 'choice length')
    angles, ranges, switch = [], [], []
    for group, c in zip(groups, choices):
        require(0 <= c < len(group), 'window index')
        start, nominal = group[c]
        for j, r in enumerate(nominal):
            i = len(angles)
            require(i < len(trims) and -4 <= trims[i] <= 4, 'trim')
            depth = int(r) + trims[i]
            require(depth > 0, 'nonpositive range')
            if j:
                require(abs(trims[i] - trims[i-1]) <= 1, 'slew')
                require(depth < ranges[-1], 'range order')
                switch.append(case['down'])
            elif i:
                require(depth > ranges[-1], 'range reset')
                switch.append(case['up'])
            angles.append(start+j)
            ranges.append(depth)
    n = len(angles)
    require(len(trims) == len(speeds) == n, 'layer count')
    require(speeds[0] == speeds[-1] == 0, 'boundary speed')
    machine, levels, width = case['machine'], case['levels'], case['window']
    grid = motion.linspace(0, machine['v_max'], levels)
    require(all(0 <= k < levels for k in speeds), 'speed index')
    velocities = [grid[k] for k in speeds]
    all_times = .005 * case['mu'] + .002 * (case['spots'] - 1)
    durations = all_times[angles].tolist()
    gaps = [(b-a)*case['pitch'] for a, b in zip(angles, angles[1:])]
    args = durations, switch, gaps, width
    require(all(d*v <= width for d, v in zip(durations, velocities)), 'aperture')
    starts = [0.]
    for i in range(1, n):
        dt = motion.calc_time_between_segments(*args, i, velocities[i-1], velocities[i], machine)
        require(math.isfinite(dt) and switch[i-1] - (dt-durations[i-1]) <= 1e-7, 'transfer')
        starts.append(starts[-1]+dt)
    total = starts[-1]+durations[-1]
    best, _ = motion.fastest(*args, machine, levels)
    require(abs(best-total) <= 1e-6, 'nonminimal time')
    cover = np.zeros(case['wet'].shape[::3])
    burden = np.zeros_like(cover)
    for a, r, t, d in zip(angles, ranges, starts, durations):
        p = math.floor(8*((t+d/2)/case['period'] + case['phase0'])) % 8
        w = case['wet'][:, p, a]
        q = case['obstruction'][p, a]
        hit = (r-case['band'] < w) & (w < r)
        cover += hit*(1-q)
        burden += hit*(q*q)
    s = len(groups)
    base = (s-1)*case['up'] + s*(7*float(all_times.min()) + 6*case['down'])
    losses = np.array([np.mean(np.maximum(case['goal']-1-cover, 0)**2),
                       np.mean(np.maximum(cover-case['goal']-1, 0)**2),
                       burden.mean(), total-base])
    ratios = losses/case['limits']
    errors = [k for k, v in zip(AXES, ratios) if not v <= 1.]
    if cover.min() < case['floor']:
        errors.append('floor')
    return dict(losses=losses.tolist(), ratios=ratios.tolist(), errors=errors,
                minimum=float(cover.min()), delivery=total)


def rss(group):
    # Count resident pages for the candidate and helpers in its process group.
    pages = 0
    for path in Path('/proc').glob('[0-9]*/stat'):
        try:
            fields = path.read_text().rsplit(')', 1)[1].split()
            if int(fields[2]) == group:
                pages += int(fields[21])
        except (OSError, UnicodeError):
            continue
    return pages * os.sysconf('SC_PAGE_SIZE')


def run(i, deadline, row):
    require(SOURCE.read_bytes().startswith(PREFIX), 'changed motion library')
    require(time.monotonic() < deadline, 'budget exhausted')
    with tempfile.TemporaryFile() as out:
        p = subprocess.Popen([sys.executable, '-IB', '/tests/invoke.py', str(i)],
                             cwd='/workspace', start_new_session=True, stdout=out,
                             stdin=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            while p.poll() is None:
                row['peak_bytes'] = max(row.get('peak_bytes', 0), rss(p.pid))
                require(row['peak_bytes'] <= 3*1024**3, 'memory')
                require(time.monotonic() < deadline, 'timeout')
                require(out.tell() <= 32768, 'oversized output')
                time.sleep(.05)
            require(p.returncode == 0, f'candidate exit {p.returncode}')
        finally:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            p.wait()
        out.seek(0)
        data = out.read(32769)
        require(len(data) <= 32768, 'size')
        return json.loads(data)


def main():
    deadline = time.monotonic()+575
    rows = []
    for i, (name, *_) in enumerate(regimes):
        row = dict(family=name, weight=1)
        start = time.monotonic()
        try:
            answer = run(i, deadline, row)
            row.update(replay(generate(i), answer))
            require(SOURCE.read_bytes().startswith(PREFIX), 'changed motion library')
        except Exception as exc:
            row['errors'] = [str(exc)[:160] or type(exc).__name__]
        row['pass'] = not row['errors']
        row['elapsed'] = time.monotonic()-start
        rows.append(row)
    means = None
    if all('ratios' in row for row in rows):
        means = np.mean([row['ratios'] for row in rows], axis=0).tolist()
    families = {row['family']: row['pass'] for row in rows}
    for i, axis in enumerate(AXES):
        families['mean_'+axis] = means is not None and means[i] <= .94
    passed = sum(row['pass'] for row in rows)
    result = dict(counts={'total':len(rows), 'pass':passed, 'fail':len(rows)-passed},
                  families=families, cases=rows, mean_ratios=means)
    Path('results.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    Path('reward.txt').write_text('1.0\n' if all(families.values()) else '0.0\n')


if __name__ == '__main__':
    main()
