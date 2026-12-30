import json, math, os, subprocess, sys, time
from pathlib import Path

LOW = [1]*4 + [.10]*2 + [1.18]*2 + [.025]*2 + [.012]*2
HIGH = [4]*4 + [.72]*2 + [1.98]*2 + [.36]*2 + [.058]*2

def fields(a, n, phase, bank):
    z = [0.0]*12
    linear, moment, marker = [], [], []
    rhos = (.08, .34, .64)
    for k in range(n):
        row = a[2 + 84*k : 2 + 84*(k + 1)]
        marker.extend(row[12:])
        i = k % len(phase)
        rho = rhos[bank[i]]
        for j, y in enumerate(row[:12]):
            prev = z[j]
            z[j] = (1.0 - rho)*y + rho*prev
            (linear if j % 6 < 3 else moment).extend((y, (1.0 - phase[i])*z[j] + phase[i]*prev))
    F = [v - int(i % 12 in (3, 7, 11)) for i, v in enumerate(a[-6144:]) if i % 12 >= 3]
    return linear, moment, marker, F

def run_suite(bench, data_dir):
    t_all = time.monotonic()
    rows = []
    for i in range(12):
        d = json.loads(Path(data_dir, f'{i}.json').read_text())
        n = int(d['replay'].split()[2])
        t = len(d['phase'])
        t0 = time.monotonic()
        out = subprocess.check_output([bench, 'fit'], input=(d['fit'] + '\n').encode()).decode()
        dt_fit = time.monotonic() - t0
        x = list(map(float, out.split()))
        assert len(x) == 12 + 2*t, len(x)
        p, f, b = x[:12], x[12:12+t], list(map(int, x[12+t:]))
        bank_err = sum(bi != ti for bi, ti in zip(b, d['bank']))
        ph_rms = math.sqrt(sum((fi - ti)**2 for fi, ti in zip(f, d['phase'])) / t)
        # Error vs true optical O and vs replay target
        err_O = [(v - u)/(h - l) for v, u, l, h in zip(p, d['optical'], LOW, HIGH)]
        err_T = [(v - u)/(h - l) for v, u, l, h in zip(p, d['target'], LOW, HIGH)]
        tiss_O = math.hypot(*err_O[:6]) / math.sqrt(6)
        intf_O = math.hypot(*err_O[6:]) / math.sqrt(6)
        tiss_T = math.hypot(*err_T[:6]) / math.sqrt(6)
        intf_T = math.hypot(*err_T[6:]) / math.sqrt(6)
        rep = list(map(float, subprocess.check_output([bench], input=(d['replay'] + ' ' + ' '.join(map(str, p)) + '\n').encode()).split()))
        pred = fields(rep, n, f, b)
        truth = fields(d['truth'], n, d['phase'], d['bank'])
        rel = [math.dist(a, z) / math.hypot(*z) for a, z in zip(pred, truth)]
        row = [tiss_T, intf_T] + rel
        rows.append((n, row))
        print(f"spec {i:2d} (n={n:2d}) {dt_fit:4.2f}s | bank_err={bank_err:2d} ph_rms={ph_rms:.5f} | "
              f"vs_O=({tiss_O:.5f},{intf_O:.5f}) | "
              f"T={row[0]:.5f} I={row[1]:.5f} L={row[2]:.5f} M={row[3]:.5f} K={row[4]:.5f} D={row[5]:.5f}", flush=True)
    print(f"Total elapsed: {time.monotonic() - t_all:.2f}s")
    print("POOLED:", [round(sum(r[1][c] for r in rows)/12, 6) for c in range(6)])
    for dur in [36, 44, 53, 62, 71, 80]:
        sub = [r[1] for r in rows if r[0] == dur]
        print(f"DUR {dur:2d}:", [round(max(s[c] for s in sub), 6) for c in range(6)])

if __name__ == '__main__':
    run_suite(sys.argv[1], sys.argv[2])
