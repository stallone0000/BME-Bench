import sys, os, hashlib, subprocess, json, threading, time, struct
from pathlib import Path
import numpy as np
import torch
from scipy.ndimage import label
from scipy.special import expit

sys.path.insert(0, "/tests")
from phantom import case, names, CASES_PER_REGIME, T_CAL

axes = ["motion", "strain", "supervision", "overlap", "flicker", "tail"]
pool = np.array([0.151, 0.0195, 0.0390, 0.0158, 0.0430, 0.152])
limits = np.array([0.190, 0.0294, 0.0510, 0.0216, 0.0520, 0.202])
CAUSAL_TOL = 1e-5
torch.set_num_threads(1)


def snapshot(root):
    live = Path("/workspace/src")
    if any(p.is_symlink() for p in (live, live / "utils")):
        raise ValueError("source directory")
    changed = []
    for line in Path("/tests/sources.sha256").read_text().splitlines():
        digest, path = line.split()
        p = Path("/workspace") / path
        if p.is_symlink() or not p.is_file():
            raise ValueError(path)
        data = p.read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            changed.append(path)
        dest = root / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        dest.chmod(0o644)
    root.chmod(0o755)
    if sorted(changed) != ["src/train.py", "src/utils/ultrasound_flow.py"]:
        raise ValueError("source integrity")
    sys.path.insert(0, str(root))


def betti_simply_connected(mask):
    fg_lbl, n_fg = label(mask)
    if n_fg != 1:
        return False
    bg = ~mask
    bg_lbl, n_bg = label(bg)
    border = np.zeros_like(bg, dtype=bool)
    border[0, :] = border[-1, :] = border[:, 0] = border[:, -1] = True
    touch = set(np.unique(bg_lbl[border & bg])) - {0}
    return (n_bg - len(touch)) == 0


def evaluate(cal, dep, flow, soft):
    from src.engine import adapt, deploy, warp_image_with_flow
    for arr, lo, hi in ((flow, -24.0, 24.0), (soft, 0.0, 1.0)):
        if not (np.isfinite(arr).all() and lo <= arr.min() and arr.max() <= hi):
            raise ValueError("range or nonfinite")
    dy, dx = np.gradient(flow, axis=(2, 3))
    det = (1.0 - dx[:, 0]) * (1.0 - dy[:, 1]) - dy[:, 0] * dx[:, 1]
    img, t, r, f, z, truth = cal
    dy_t, dx_t = np.gradient(truth, axis=(2, 3))
    active = z[1:] >= -5.0
    motion = np.linalg.norm(flow - truth, axis=1)[active].mean()
    strain = np.sqrt(
        (dx[:, 0] - dx_t[:, 0]) ** 2
        + (dy[:, 0] - dy_t[:, 0]) ** 2
        + (dx[:, 1] - dx_t[:, 1]) ** 2
        + (dy[:, 1] - dy_t[:, 1]) ** 2
    )[active].mean()
    supervision = np.abs(soft - expit(z))[np.abs(z) <= 3.0].mean()

    w = adapt(img, t, r, f, flow, soft)
    d_img, d_teacher, _, d_features, d_z, true_flow = dep
    logits = deploy(
        torch.from_numpy(d_img),
        torch.from_numpy(d_teacher),
        torch.from_numpy(d_features),
        w,
    ).numpy()
    if not np.isfinite(logits).all():
        raise ValueError("deployment")
    p = expit(logits)
    p_gt = expit(d_z)
    mask, ref = logits > 0.0, d_z > 0.0
    a, b = mask.sum((1, 2)), ref.sum((1, 2))
    overlap = (mask ^ ref).sum((1, 2)) / np.maximum(a + b, 1)
    err = (p - p_gt).astype(np.float32)
    prev_err = warp_image_with_flow(torch.from_numpy(err[:-1, None]), true_flow)[:, 0].numpy()
    band = np.abs(d_z) <= 3.0
    flicker = np.abs(err[1:] - prev_err)[band[1:]].mean()
    tail_arr = np.sort(np.abs(err)[band])
    tail = tail_arr[int(np.ceil(0.95 * (len(tail_arr) - 1)))]
    topo_ok = all(betti_simply_connected(m) for m in mask)
    metrics = np.array([motion, strain, supervision, overlap.mean(), flicker, tail], dtype=float)
    bounds = [
        float(det.min()),
        float(det.max()),
        float(np.abs(a / b - 1.0).max()),
        float(overlap.max()),
        bool(topo_ok),
    ]
    if not np.isfinite(metrics).all() or not np.isfinite(bounds[:4]).all():
        raise ValueError("nonfinite")
    return metrics, bounds


def watch(proc, peak):
    while proc.poll() is None:
        try:
            mem = sum(
                int(Path("/proc/%s/statm" % pid).read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE")
                for pid in (os.getpid(), proc.pid)
            )
        except (OSError, IndexError):
            return
        peak[0] = max(peak[0], mem)
        if mem >= 3 * 1024 ** 3:
            proc.kill()
            return
        time.sleep(0.05)


def infer(proc, im, te, re_orig, fe):
    n_frames = int(im.shape[0])
    proc.stdin.write(struct.pack("<i", n_frames))
    for data in (im, te, re_orig[:, :, ::-1], fe):
        proc.stdin.write(np.ascontiguousarray(data, dtype=np.float32).tobytes())
    proc.stdin.flush()

    def read(shape):
        size = 4 * int(np.prod(shape))
        buf = proc.stdout.read(size)
        if len(buf) != size:
            raise EOFError("worker truncated output")
        return np.frombuffer(buf, "f").copy().reshape(shape)

    return read((n_frames - 1, 2, 80, 96)), read((n_frames, 80, 96))


def main(root, logs):
    records, causal_checks, families = [], [], {}
    peak = [0]
    proc = None
    error = None
    total_cases = CASES_PER_REGIME * len(names)
    try:
        snapshot(root)
        (root / "worker.py").write_bytes(Path("/tests/worker.py").read_bytes())
        (root / "worker.py").chmod(0o644)
        proc = subprocess.Popen(
            [sys.executable, "-IB", "worker.py"],
            cwd=root,
            user=65534,
            group=65534,
            extra_groups=[],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            env=dict(os.environ, HOME="/tmp"),
        )
        threading.Thread(target=watch, args=(proc, peak), daemon=True).start()

        # Run all 96 hidden cases, plus 1 strict causality audit per regime (6 perturb + 6 truncate)
        prev_donor = None
        for i in range(total_cases):
            cal, dep = case(i)
            flow, soft = infer(proc, cal[0], cal[1], cal[2], cal[3])
            values, (low, high, area, worst, topo) = evaluate(cal, dep, flow, soft)
            records.append(
                dict(
                    id=i,
                    family=names[i // CASES_PER_REGIME],
                    metrics=values.tolist(),
                    det_min=low,
                    det_max=high,
                    area=area,
                    worst=worst,
                    topo=topo,
                    ok=bool(
                        low >= 0.55
                        and high <= 1.55
                        and area <= 0.10
                        and worst <= 0.065
                        and topo
                    ),
                )
            )
            # Audit causality on case j=0 of every regime (alternating future-perturbation & prefix-truncation)
            if i % CASES_PER_REGIME == 0:
                reg_idx = i // CASES_PER_REGIME
                cutoff = 4 + (reg_idx % 4)  # cutoffs in {4, 5, 6, 7}
                if reg_idx % 2 == 0:
                    # Future-frame perturbation: replace frames > cutoff with frames from another sweep
                    if prev_donor is None:
                        donor_cal, _ = case(CASES_PER_REGIME)
                    else:
                        donor_cal = prev_donor
                    im_p, t_p, r_p, f_p = [a.copy() for a in cal[:4]]
                    im_p[cutoff + 1:] = donor_cal[0][cutoff + 1:]
                    t_p[cutoff + 1:] = donor_cal[1][cutoff + 1:]
                    r_p[cutoff + 1:] = donor_cal[2][cutoff + 1:]
                    f_p[cutoff + 1:] = donor_cal[3][cutoff + 1:]
                    flow_a, soft_a = infer(proc, im_p, t_p, r_p, f_p)
                    df = float(np.max(np.abs(flow[:cutoff] - flow_a[:cutoff])))
                    ds = float(np.max(np.abs(soft[:cutoff + 1] - soft_a[:cutoff + 1])))
                    mode = "perturb"
                else:
                    # Prefix truncation: pass only frames 0..cutoff (length cutoff+1)
                    flow_a, soft_a = infer(
                        proc,
                        cal[0][:cutoff + 1],
                        cal[1][:cutoff + 1],
                        cal[2][:cutoff + 1],
                        cal[3][:cutoff + 1],
                    )
                    df = float(np.max(np.abs(flow[:cutoff] - flow_a)))
                    ds = float(np.max(np.abs(soft[:cutoff + 1] - soft_a)))
                    mode = "truncate"
                prev_donor = cal[:4]
                causal_checks.append(
                    dict(
                        family=names[reg_idx],
                        mode=mode,
                        cutoff=cutoff,
                        flow_diff=df,
                        soft_diff=ds,
                        ok=bool(np.isfinite(df) and np.isfinite(ds) and df <= CAUSAL_TOL and ds <= CAUSAL_TOL),
                    )
                )

        proc.stdin.write(struct.pack("<i", 0))
        proc.stdin.flush()
        proc.stdin.close()
        if proc.stdout.read(1) or proc.wait() != 0:
            raise ValueError("worker exit")
    except Exception as exc:
        error = str(exc)[:180] or type(exc).__name__
    finally:
        if proc is not None and proc.poll() is None:
            proc.kill()
            proc.wait()

    for i in range(len(records), total_cases):
        records.append(dict(id=i, family=names[i // CASES_PER_REGIME], ok=False, error=error))
    for reg_idx in range(len(causal_checks), len(names)):
        causal_checks.append(dict(family=names[reg_idx], ok=False, error=error))

    def summarize(rows, cap):
        if len(rows) not in (CASES_PER_REGIME, len(names)) or any("metrics" not in row for row in rows):
            return dict(ok=False)
        v = np.mean([row["metrics"] for row in rows], axis=0, dtype=float)
        return dict(
            metrics=v.tolist(),
            failed=[k for k, m, c in zip(axes, v, cap) if m > c],
            ok=bool(np.isfinite(v).all() and (v <= cap).all()),
        )

    for i, key in enumerate(names):
        families[key] = summarize(records[CASES_PER_REGIME * i:CASES_PER_REGIME * (i + 1)], limits)
    families["pooled"] = summarize(list(families.values()), pool)
    checks = records + causal_checks + list(families.values()) + [dict(ok=error is None)]
    passed = sum(bool(row["ok"]) for row in checks)
    result = dict(
        counts={"total": len(checks), "pass": passed, "fail": len(checks) - passed},
        axes=axes,
        cases=records,
        causality=causal_checks,
        families=families,
        error=error,
        peak_bytes=peak[0],
    )
    (logs / "results.json").write_text(json.dumps(result, allow_nan=False, indent=2))
    (logs / "reward.txt").write_text("1.0\n" if passed == len(checks) else "0.0\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
