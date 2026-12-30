import sys, ast, json, subprocess, time, os, signal, tempfile
from pathlib import Path
sys.path.insert(0, '/tests')
import numpy as np
import torch
from bouts import bout, names, ROM_MIN, ROM_MAX, V_MAX, A_MAX, N_SAMPLES
from graph import SensorGraph
from trajectory import Trajectory

root = Path(sys.argv[1])
cases = []
families = {}

def check(name, ok, **data):
    families[name] = bool(ok)
    cases.append(dict(name=name, **{'pass': bool(ok)}, **data))

def validate(name):
    raw = (Path('/workspace') / name).read_bytes()
    def parts(data):
        left, body = data.split(b'        # BEGIN EDIT\n')
        body, right = body.split(b'        # END EDIT')
        return left, body, right
    a, b, c = parts(raw)
    x, _, y = parts(Path('/tests', name).read_bytes())
    if (a, c) != (x, y) or any(line.strip() and not line.startswith(b' ' * 8) for line in b.splitlines()):
        raise ValueError('outside edits')
    tree = ast.parse(raw.decode())
    compile(tree, name, 'exec')
    return raw

def run_worker(method, inputs, lengths, width, tag):
    wd = root / tag
    wd.mkdir()
    for name, data in files.items():
        (wd / name).write_bytes(data)
    with tempfile.TemporaryFile(dir=root) as src, tempfile.TemporaryFile(dir=root) as dst:
        for row in inputs:
            for arr in row:
                np.save(src, arr, allow_pickle=False)
        src.seek(0)
        p = subprocess.Popen(
            [sys.executable, '-IB', '/tests/worker.py', method, str(len(lengths))],
            cwd=wd, stdin=src, stdout=dst, stderr=subprocess.DEVNULL, start_new_session=True,
        )
        peak = 0
        stat = Path('/sys/fs/cgroup/memory.stat')
        def anon():
            return int(dict(line.split() for line in stat.read_text().splitlines())['anon']) // 1024 if stat.exists() else 0
        base = anon()
        try:
            while p.poll() is None:
                try:
                    status = Path(f'/proc/{p.pid}/status').read_text()
                    peak = max(peak, anon() - base, int(status.split('VmHWM:')[1].split()[0]))
                except (OSError, IndexError):
                    pass
                if peak > 3 * 1024 ** 2:
                    raise ValueError(tag + ' memory limit')
                time.sleep(0.05)
        finally:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            p.wait()
        expected_bytes = sum(lengths) * width * 8
        if p.returncode or dst.tell() != expected_bytes:
            raise ValueError(tag + ' invalid output or crash')
        dst.seek(0)
        raw = np.fromfile(dst, dtype=np.float64)
        if not np.isfinite(raw).all():
            raise ValueError(tag + ' nonfinite')
        out = []
        offset = 0
        for ln in lengths:
            chunk = raw[offset:offset + ln * width]
            offset += ln * width
            out.append(chunk)
        return out, peak

axes = ['mm', 'uV', 'deg', 'deg_s', 'waveform', 'win1s_deg']
REGIME_CAPS = [0.362, 0.115, 0.343, 13.80, 5.11, 0.945]
POOLED_CAPS = [0.256, 0.102, 0.301, 12.15, 4.67, 0.685]

def rms(x):
    return float(np.sqrt(np.mean(x * x)))

def worst_1s_rms(err):
    sq = np.mean(err * err, axis=1)
    cs = np.concatenate(([0.0], np.cumsum(sq)))
    return float(np.sqrt(np.max((cs[100:] - cs[:-100]) / 100.0)))

def limits(name, values, caps):
    errors = np.mean(values, axis=0)
    check(name, bool(np.all(errors <= caps)), errors=dict(zip(axes, [float(v) for v in errors])), ceilings=caps)

try:
    files = {n: validate(n) for n in ('graph.py', 'trajectory.py')}
    check('integrity', True)
    data = [bout(i) for i in range(48)]

    # --- Stage 1: full 48-bout restore ---
    chunks1, peak1 = run_worker('restore', [v[0] for v in data], [N_SAMPLES] * 48, 14, 'restore')
    check('restore', True, peak_kib=peak1)
    z = np.empty((48, N_SAMPLES, 12), dtype=np.float64)
    d = np.empty((48, N_SAMPLES, 2), dtype=np.float64)
    for i, ch in enumerate(chunks1):
        z[i] = ch[:N_SAMPLES * 12].reshape(N_SAMPLES, 12)
        d[i] = ch[N_SAMPLES * 12:].reshape(N_SAMPLES, 2)

    # --- Stage 1 strict causality audit (4 perturbation + 4 truncation probes) ---
    probe_specs = [(0, 380, 1), (16, 520, 17), (36, 640, 37), (44, 460, 45)]
    p1_inputs, p1_lengths = [], []
    for idx, cut, donor in probe_specs:
        eeg_pert = data[idx][0][0].copy()
        eeg_pert[cut:] = data[donor][0][0][cut:]
        p1_inputs.append((eeg_pert, *data[idx][0][1:]))
        p1_lengths.append(N_SAMPLES)
        p1_inputs.append((data[idx][0][0][:cut].copy(), *data[idx][0][1:]))
        p1_lengths.append(cut)
    p1_out, _ = run_worker('restore', p1_inputs, p1_lengths, 14, 'causal_restore')
    max_leak_r = 0.0
    for k, (idx, cut, _) in enumerate(probe_specs):
        ch_pert = p1_out[2 * k]
        zp = ch_pert[:N_SAMPLES * 12].reshape(N_SAMPLES, 12)
        dp = ch_pert[N_SAMPLES * 12:].reshape(N_SAMPLES, 2)
        ch_trunc = p1_out[2 * k + 1]
        zt = ch_trunc[:cut * 12].reshape(cut, 12)
        dt_arr = ch_trunc[cut * 12:].reshape(cut, 2)
        max_leak_r = max(
            max_leak_r,
            float(np.max(np.abs(zp[:cut] - z[idx, :cut]))),
            float(np.max(np.abs(dp[:cut] - d[idx, :cut]))),
            float(np.max(np.abs(zt - z[idx, :cut]))),
            float(np.max(np.abs(dt_arr - d[idx, :cut]))),
        )
    check('causal_restore', max_leak_r <= 1e-9, max_future_leak=max_leak_r)

    # --- Fixed causal graph encoding in trusted judge process ---
    tokens = []
    for zi, ((_, xyz, lead, *_), _, _) in zip(z, data):
        tokens.append(SensorGraph(xyz, lead).encode(zi @ lead.T))

    # --- Stage 2: full 48-bout decode ---
    s2_inputs = [(tok, data[i][0][1], data[i][0][2], data[i][1]) for i, tok in enumerate(tokens)]
    chunks2, peak2 = run_worker('decode', s2_inputs, [N_SAMPLES] * 48, 6, 'decode')
    check('decode', True, peak_kib=peak2)
    angles = np.stack([ch.reshape(N_SAMPLES, 6) for ch in chunks2], axis=0)

    # --- Stage 2 strict causality audit (4 perturbation + 4 truncation probes) ---
    p2_inputs, p2_lengths = [], []
    for idx, cut, donor in probe_specs:
        tok_pert = tokens[idx].copy()
        tok_pert[cut:] = tokens[donor][cut:]
        p2_inputs.append((tok_pert, data[idx][0][1], data[idx][0][2], data[idx][1]))
        p2_lengths.append(N_SAMPLES)
        p2_inputs.append((tokens[idx][:cut].copy(), data[idx][0][1], data[idx][0][2], data[idx][1]))
        p2_lengths.append(cut)
    p2_out, _ = run_worker('decode', p2_inputs, p2_lengths, 6, 'causal_decode')
    max_leak_d = 0.0
    for k, (idx, cut, _) in enumerate(probe_specs):
        ap = p2_out[2 * k].reshape(N_SAMPLES, 6)
        at = p2_out[2 * k + 1].reshape(cut, 6)
        max_leak_d = max(
            max_leak_d,
            float(np.max(np.abs(ap[:cut] - angles[idx, :cut]))),
            float(np.max(np.abs(at - angles[idx, :cut]))),
        )
    check('causal_decode', max_leak_d <= 1e-9, max_future_leak=max_leak_d)

    # --- Score all 48 bouts: hard safety invariants + 6 continuous axes ---
    loss = Trajectory()
    scores = []
    for i, (((_, _, lead, *_), _, (D, X, Y)), a) in enumerate(zip(data, angles)):
        v = np.diff(a, axis=0) * 100.0
        acc = np.diff(v, axis=0) * 100.0
        max_z = float(np.max(np.abs(z[i])))
        max_d = float(np.max(np.abs(d[i])))
        max_v = float(np.max(np.abs(v)))
        max_acc = float(np.max(np.abs(acc)))
        rom_ok = bool(np.all(a >= ROM_MIN) and np.all(a <= ROM_MAX))
        bounds_ok = bool(rom_ok and max_z <= 1.6 and max_d <= 5.0 and max_v <= V_MAX and max_acc <= A_MAX)
        pred = torch.tensor(a.T, dtype=torch.float32)
        target = torch.tensor(Y.T, dtype=torch.float32)
        scores.append([
            rms(d[i] - D),
            rms(z[i] @ lead.T - X),
            float(np.mean(np.abs(a - Y))),
            rms(v - np.diff(Y, axis=0) * 100.0),
            float(loss(pred, target) - loss(target, target)),
            worst_1s_rms(a - Y),
        ])
        check(
            names[i // 4] + '/' + str(i % 4),
            bounds_ok,
            rom_ok=rom_ok,
            maxima=[max_z, max_d, max_v, max_acc],
            errors=dict(zip(axes, scores[-1])),
        )

    pooled = []
    for i, name in enumerate(names):
        rows = scores[4 * i:4 * i + 4]
        limits(name, rows, REGIME_CAPS)
        pooled.append(np.mean(rows, axis=0))
    limits('pooled', pooled, POOLED_CAPS)
except Exception as exc:
    check('execution', False, error=str(exc)[:180])

passed = sum(families.values())
report = dict(
    counts={'total': len(cases), 'pass': passed, 'fail': len(cases) - passed},
    families=families,
    cases=cases,
)
Path('results.json').write_text(json.dumps(report, allow_nan=False))
if passed == len(cases):
    Path('reward.txt').write_text('1.0\n')
