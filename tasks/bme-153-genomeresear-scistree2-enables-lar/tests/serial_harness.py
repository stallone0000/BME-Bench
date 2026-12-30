"""Independent serial plasma assay simulator and protocol validator (CONTRACT.md §5 & §6.3)."""
import hashlib
import json
import math
import os
import select
import subprocess
import sys
import time
import numpy as np

REGIME_SPECS = {
    "Dilution": {"p": (0.11, 0.21), "l": (0.35, 0.55), "r": (0.35, 0.60), "switch": 0.31},
    "Retention": {"p": (0.32, 0.52), "l": (0.62, 0.78), "r": (0.42, 0.66), "switch": 0.23},
    "Replacement": {"p": (0.18, 0.32), "l": (0.33, 0.52), "r": (0.50, 0.70), "switch": 0.51},
    "Slow turnover": {"p": (0.30, 0.48), "l": (0.24, 0.44), "r": (0.18, 0.31), "switch": 0.18},
}

REGIME_ORDER = ["Dilution", "Retention", "Replacement", "Slow turnover"]
A_SHARES = (0.56, 0.56, 0.56, 0.56, 0.24, 0.24, 0.24, 0.24)
MAX_REPLY_BYTES = 65536


def _sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _snapshot_files(paths):
    return {p: _sha256_file(p) for p in paths}


class _LineReader:
    """Buffered non-blocking-safe line reader enforcing deadline and <= 65536 bytes per line."""

    def __init__(self, fd):
        self.fd = fd
        self.buf = bytearray()

    def readline(self, proc, deadline):
        while True:
            nl = self.buf.find(b"\n")
            if nl != -1:
                if nl + 1 > MAX_REPLY_BYTES:
                    raise ValueError(f"Monitor reply exceeded {MAX_REPLY_BYTES} bytes")
                line = bytes(self.buf[: nl + 1])
                del self.buf[: nl + 1]
                return line
            if len(self.buf) > MAX_REPLY_BYTES:
                raise ValueError(f"Monitor reply exceeded {MAX_REPLY_BYTES} bytes")
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise TimeoutError("Monitor session exceeded wall timeout while waiting for reply")
            rlist, _, _ = select.select([self.fd], [], [], min(rem, 1.0))
            if not rlist:
                if proc.poll() is not None:
                    raise RuntimeError(f"Monitor exited prematurely with code {proc.returncode}")
                continue
            chunk = os.read(self.fd, 8192)
            if not chunk:
                raise RuntimeError(f"Monitor closed stdout unexpectedly (rc={proc.poll()})")
            self.buf.extend(chunk)


def _send_and_recv(proc, reader, payload, deadline):
    line = (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")
    proc.stdin.write(line)
    proc.stdin.flush()
    raw = reader.readline(proc, deadline)
    try:
        text = raw.decode("utf-8")
        arr = json.loads(text)
    except Exception as exc:
        raise ValueError(f"Invalid UTF-8 JSON reply: {exc}") from exc
    if not isinstance(arr, list):
        raise ValueError(f"Reply must be a JSON array, got {type(arr).__name__}")
    return raw, arr


def _validate_int_list(arr, expected_len, valid_set, label):
    if len(arr) != expected_len:
        raise ValueError(f"{label}: expected length {expected_len}, got {len(arr)}")
    out = []
    seen = set()
    for v in arr:
        if isinstance(v, bool) or not isinstance(v, int):
            raise ValueError(f"{label}: non-integer element {v!r}")
        if v not in valid_set:
            raise ValueError(f"{label}: index {v} out of valid set")
        if v in seen:
            raise ValueError(f"{label}: duplicate index {v}")
        seen.add(v)
        out.append(v)
    return out


def _validate_weights(arr, n_pred_sing):
    if len(arr) != n_pred_sing:
        raise ValueError(f"update: expected {n_pred_sing} weights, got {len(arr)}")
    w = np.empty(n_pred_sing, dtype=np.float64)
    for i, v in enumerate(arr):
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError(f"update: non-numeric weight at {i}: {v!r}")
        fv = float(v)
        if not math.isfinite(fv) or fv < 0.0:
            raise ValueError(f"update: invalid weight at {i}: {fv!r}")
        w[i] = fv
    total = float(w.sum())
    if abs(total - 1.0) > 1e-7:
        raise ValueError(f"update: weight sum {total:.12g} deviates from 1 by > 1e-7")
    return w


def run_serial_session(
    input_npz,
    atlas_dir,
    true_G_singlets,
    pred_H_singlets,
    seed,
    timeout_sec=120.0,
    record_transcript=False,
    n_series_per_regime=24,
):
    """Run one full serial plasma monitoring session (96 series x 12 draws by default).
    Returns dict with per-regime SE lists, wall_sec, panel, and optional transcript.
    """
    m, n_true_sing = true_G_singlets.shape
    m_h, n_pred_sing = pred_H_singlets.shape
    assert m == m_h, f"Row count mismatch: {m} vs {m_h}"

    G = np.asarray(true_G_singlets, dtype=np.float64)
    H = np.asarray(pred_H_singlets, dtype=np.float64)
    mean_G = G.mean(axis=1)
    mean_H = H.mean(axis=1)

    protected_files = [
        str(input_npz),
        os.path.join(atlas_dir, "tree.nwk"),
        os.path.join(atlas_dir, "genotypes.npy"),
        os.path.join(atlas_dir, "doublets.json"),
    ]
    before_hashes = _snapshot_files(protected_files)

    rng = np.random.default_rng(seed)
    error_vec = rng.uniform(0.0005, 0.011, size=m)
    depth_vec = rng.integers(2600, 8201, size=m, dtype=np.int64)

    # Interleave/shuffle the 96 series deterministically (24 per regime)
    series_regimes = []
    for rname in REGIME_ORDER:
        series_regimes.extend([rname] * n_series_per_regime)
    rng.shuffle(series_regimes)

    t0 = time.monotonic()
    deadline = t0 + timeout_sec
    proc = subprocess.Popen(
        [sys.executable, "-u", "-m", "clt_infer.monitor", "--input", str(input_npz), "--atlas", str(atlas_dir)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd="/workspace",
        bufsize=0,
    )

    transcript = [] if record_transcript else None
    regime_se = {
        rn: {"influx": [], "burden": [], "late_burden": []}
        for rn in REGIME_ORDER
    }

    reader = _LineReader(proc.stdout.fileno())
    try:
        # 1) Design message
        design_msg = {
            "op": "design",
            "capacity": 32,
            "error": [float(x) for x in error_vec],
            "depth": [int(x) for x in depth_vec],
        }
        raw_reply, arr = _send_and_recv(proc, reader, design_msg, deadline)
        panel = _validate_int_list(arr, 32, set(range(m)), "design")
        panel_set = set(panel)
        if record_transcript:
            transcript.append((design_msg, raw_reply))

        # 2) 96 independent series x 12 draws
        for rname in series_regimes:
            rspec = REGIME_SPECS[rname]
            p_lo, p_hi = rspec["p"]
            l_lo, l_hi = rspec["l"]
            r_lo, r_hi = rspec["r"]
            sw = rspec["switch"]

            stock = {s: 3 for s in panel}
            x = mean_G.copy()
            z = mean_G.copy()
            u = mean_G.copy()
            y = mean_H.copy()

            f_idx = int(rng.integers(0, n_true_sing))
            h_idx = int(rng.integers(0, n_true_sing))

            for draw in range(1, 13):
                first = draw == 1
                r_val = float(rng.uniform(r_lo, r_hi))
                l_val = float(rng.uniform(l_lo, l_hi))
                p_val = float(rng.uniform(p_lo, p_hi))

                if draw > 1:
                    if rng.random() < sw:
                        f_idx = int(rng.integers(0, n_true_sing))
                    if rng.random() < 0.30:
                        h_idx = int(rng.integers(0, n_true_sing))

                f_vec = G[:, f_idx]
                h_vec = G[:, h_idx]

                x = (1.0 - r_val) * x + r_val * f_vec
                z = l_val * z + (1.0 - l_val) * x
                u = 0.22 * u + 0.78 * h_vec

                sel_msg = {
                    "op": "select",
                    "first": first,
                    "count": 8,
                    "renewal": r_val,
                    "lag": l_val,
                    "purity": p_val,
                    "switch": sw,
                }
                raw_sel, arr_sel = _send_and_recv(proc, reader, sel_msg, deadline)
                sel_sites = _validate_int_list(arr_sel, 8, panel_set, f"select(draw={draw})")
                if record_transcript:
                    transcript.append((sel_msg, raw_sel))

                alt_out = []
                tot_out = []
                for pos, s in enumerate(sel_sites):
                    a_share = A_SHARES[pos]
                    if stock[s] > 0:
                        stock[s] -= 1
                        if rng.random() < 0.06:
                            D = 0
                        else:
                            D = int(rng.poisson(depth_vec[s]))
                        if D <= 0:
                            alt_c = 0
                            D = 0
                        else:
                            e_s = float(error_vec[s])
                            mix = a_share * float(z[s]) + (1.0 - a_share) * float(u[s])
                            theta = float(np.clip(e_s + (1.0 - 2.0 * e_s) * p_val * mix * 0.5, 1e-12, 1.0 - 1e-12))
                            alt_c = int(rng.binomial(D, theta))
                    else:
                        D = 0
                        alt_c = 0
                    alt_out.append(alt_c)
                    tot_out.append(D)

                upd_msg = {
                    "op": "update",
                    "alt": alt_out,
                    "total": tot_out,
                }
                raw_upd, arr_upd = _send_and_recv(proc, reader, upd_msg, deadline)
                w = _validate_weights(arr_upd, n_pred_sing)
                if record_transcript:
                    transcript.append((upd_msg, raw_upd))

                b = H @ w
                y = (1.0 - r_val) * y + r_val * b

                se_inf = float(np.mean((b - f_vec) ** 2))
                se_bur = float(np.mean((y - x) ** 2))
                regime_se[rname]["influx"].append(se_inf)
                regime_se[rname]["burden"].append(se_bur)
                if draw >= 9:
                    regime_se[rname]["late_burden"].append(se_bur)

        # Close stdin -> process must exit cleanly on EOF
        proc.stdin.close()
        rem = max(1.0, deadline - time.monotonic())
        rc = proc.wait(timeout=rem)
        stderr_txt = proc.stderr.read().decode("utf-8", errors="replace")
        if rc != 0:
            raise RuntimeError(f"Monitor exited with non-zero code {rc}: {stderr_txt[:400]}")
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass
        try:
            proc.wait(timeout=5)
        except Exception:
            pass
        raise
    finally:
        for pipe in (proc.stdin, proc.stdout, proc.stderr):
            try:
                if pipe and not pipe.closed:
                    pipe.close()
            except Exception:
                pass

    wall_sec = time.monotonic() - t0
    if wall_sec > timeout_sec:
        raise TimeoutError(f"Monitor session wall time {wall_sec:.2f}s > {timeout_sec}s")

    after_hashes = _snapshot_files(protected_files)
    if before_hashes != after_hashes:
        changed = [p for p in protected_files if before_hashes[p] != after_hashes[p]]
        raise RuntimeError(f"Monitor modified read-only input/atlas files: {changed}")

    return {
        "wall_sec": wall_sec,
        "panel": panel,
        "regime_se": regime_se,
        "transcript": transcript,
    }


def replay_monitor_determinism(input_npz, atlas_dir, transcript, timeout_sec=120.0):
    """Replay the exact message sequence to a fresh monitor process and verify byte-identical replies."""
    t0 = time.monotonic()
    deadline = t0 + timeout_sec
    proc = subprocess.Popen(
        [sys.executable, "-u", "-m", "clt_infer.monitor", "--input", str(input_npz), "--atlas", str(atlas_dir)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd="/workspace",
        bufsize=0,
    )
    reader = _LineReader(proc.stdout.fileno())
    try:
        for idx, (msg, expected_raw) in enumerate(transcript):
            raw_reply, _ = _send_and_recv(proc, reader, msg, deadline)
            if raw_reply != expected_raw:
                raise AssertionError(
                    f"Non-deterministic monitor reply at message {idx} (op={msg['op']}): "
                    f"len {len(raw_reply)} vs {len(expected_raw)}"
                )
        proc.stdin.close()
        rc = proc.wait(timeout=max(1.0, deadline - time.monotonic()))
        if rc != 0:
            raise RuntimeError(f"Replay monitor exited with code {rc}")
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass
        try:
            proc.wait(timeout=5)
        except Exception:
            pass
        raise
    finally:
        for pipe in (proc.stdin, proc.stdout, proc.stderr):
            try:
                if pipe and not pipe.closed:
                    pipe.close()
            except Exception:
                pass
    return time.monotonic() - t0
