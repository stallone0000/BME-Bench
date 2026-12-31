#!/usr/bin/env bash
# Control 3: decoupled/static (valid markers, projects hint + circular smoothing, ignores memory/temporal coupling)
set -euo pipefail

python3 - <<'EOF'
p = "/workspace/adapter.py"
txt = open(p).read()
b = txt.index("# BEGIN EDIT") + len("# BEGIN EDIT")
e = txt.index("# END EDIT")
body = """

def _project_geometry(c_in):
    c = np.asarray(c_in, dtype=np.float64).copy()
    c = np.nan_to_num(c, nan=20.0, posinf=43.0, neginf=4.0)
    for _ in range(8):
        c[0] = np.clip(c[0], 4.0, 41.0)
        c[1] = np.clip(c[1], 6.0, 43.0)
        deficit = np.maximum(0.0, 2.005 - (c[1] - c[0]))
        if deficit.max() > 0.0:
            c[0] -= 0.5 * deficit
            c[1] += 0.5 * deficit
            c[0] = np.clip(c[0], 4.0, 41.0)
            c[1] = np.clip(c[1], np.maximum(6.0, c[0] + 2.005), 43.0)
        changed = False
        for s in range(2):
            v = c[s]
            for _ in range(48):
                nxt = np.roll(v, -1)
                prv = np.roll(v, 1)
                v_new = np.minimum(v, np.minimum(nxt, prv) + 3.98)
                if np.all(v_new == v):
                    break
                v = v_new
                changed = True
            c[s] = v
        if not changed and (c[1] - c[0]).min() >= 2.0:
            break
    c32 = c.astype(np.float32)
    c64 = c32.astype(np.float64)
    c64[0] = np.clip(c64[0], 4.0, 41.0)
    c64[1] = np.clip(c64[1], np.maximum(6.0, c64[0] + 2.0), 43.0)
    return c64.astype(np.float32)


def decode(t, phase, features, hint, history):
    c = _project_geometry(hint).astype(np.float64)
    for s in range(2):
        c[s] = 0.25 * np.roll(c[s], -1) + 0.50 * c[s] + 0.25 * np.roll(c[s], 1)
    return _project_geometry(c), 0.0

"""
open(p, "w").write(txt[:b] + body + txt[e:])
EOF
