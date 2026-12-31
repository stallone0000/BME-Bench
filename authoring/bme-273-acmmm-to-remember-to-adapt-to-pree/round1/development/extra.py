from pathlib import Path
p=Path('tests/phantom.py')
s=p.read_text()
s=s[:s.index('def tracking(')]+'''def tangent(rng):
    axis = rng.normal(size=3) + rng.normal() * .72
    return axis / np.linalg.norm(axis)


def tracking(rng, count, activity, fixed, seen):
    # Boundary crossings at stable landmarks coexist with changing
    # occlusion boundaries. Preview transport also loses individual tiles.
    cal, meas = np.zeros((2, N_FRAMES, 10, 3))
    pool = [r for r in range(8) if r not in fixed]
    active = dict(fixed)
    for r in rng.choice(pool, count - len(fixed), replace=False):
        active[r] = tangent(rng)
    for r in range(10):
        bad = rng.integers(3, 9)
        num = 0
        if r in active:
            num = rng.integers(3, 6) if seen and r in fixed else rng.integers(12, 21)
        idx = rng.choice(N_FRAMES, bad + num, replace=False)
        error = rng.normal(size=(bad, 3))
        error /= np.linalg.norm(error, axis=1, keepdims=True)
        cal[idx[:bad], r] = error * rng.uniform(18, 43, (bad,1))
        if not num:
            continue
        axis = active[r]
        jump = rng.choice([-1., 1.], num) * rng.uniform(19, 41, num)
        cal[idx[bad:], r] = jump[:, None] * axis
        amp = activity * rng.uniform(4.2, 7.2)
        wave = gen_disturbance_wave(rng, amp, rng.uniform(.24, .68), True)
        meas[:, r] = wave[:, None] * (axis + rng.normal(0., .009, 3))
    return [(a - a.mean(0)).reshape(N_FRAMES, -1) for a in (cal, meas)]


'''+s[s.index('def generate_stream('):]
s=s.replace('        camera["mix"]', '''        camera["fixed"] = {r: tangent(rng) for r in rng.choice(8, 2, replace=False)}
        camera["mix"]''').replace('tracking(rng, count, spec["activity"])','tracking(rng, count, spec["activity"], st["fixed"], seen)')
p.write_text(s)
