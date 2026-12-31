#!/usr/bin/env python3
"""Independent Blind Verifier for bme-271-journalofneu-spec2volcamu-net-a-sp.

Strictly implements every interface, physical, numerical, statistical, memory,
timing, and anti-bypass contract specified in CONTRACT.md.
"""
import ast
import errno
import fcntl
import gc
import hashlib
import json
import os
import select
import struct
import subprocess
import sys
import tempfile
import time
import traceback

import numpy as np

# Ensure single-threaded numerical libraries before importing torch/instrument
for _var in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "TORCH_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_var] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch
torch.set_num_threads(1)

WORKSPACE = "/workspace"
LOG_DIR = "/logs/verifier"
INSTRUMENT_PATH = os.path.join(WORKSPACE, "instrument.py")
MODEL_PATH = os.path.join(WORKSPACE, "model.py")

EXPECTED_INSTRUMENT_SHA256 = (
    "f409329d4c4f880ecbea38bf36fa783882ee50d658c3b38ada74b63bb065f51a"
)

REFERENCE_MODEL_SRC = '''import numpy as np
import torch.nn as nn
from instrument import features, maps, volumes


class SpectrogramEncoder(nn.Module):
    def restore(self, power, lead, spectra):
        pass

    def forward(self, power, lead, spectra):
        a = self.restore(power, lead, spectra)
        return a, features(a, spectra)


class VolumeDecoder(nn.Module):
    def calibrate(self, response, basis, paired):
        pass

    def forward(self, response, atlas, mask, paired):
        basis = maps(atlas, mask)
        coeff = self.calibrate(response, basis, paired)
        return coeff, volumes(coeff, basis)


class Reconstruction(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = SpectrogramEncoder()
        self.decoder = VolumeDecoder()

    def forward(self, power, lead, spectra, atlas, mask, paired):
        activity, response = self.encoder(power, lead, spectra)
        coeff, volume = self.decoder(response, atlas, mask, paired)
        return activity, coeff, volume
'''

POOLED_LIMITS = {
    "source": 0.214,
    "volume": 0.314,
    "structure": 0.234,
    "active": 0.215,
    "quiet": 0.0386,
}

REGIME_LIMITS = {
    "source": 0.219,
    "volume": 0.333,
    "structure": 0.240,
    "active": 0.225,
    "quiet": 0.040,
}

REGIME_NAMES = [
    "F4_regime_0_shift_drain",
    "F5_regime_1_shift_vigil",
    "F6_regime_2_interf_drain",
    "F7_regime_3_interf_vigil",
]

READY_DEADLINE_SEC = 30.0
READ_DEADLINE_SEC = 45.0
CASCADE_DEADLINE_SEC = 45.0
MAX_TOTAL_VMHWM_MIB = 2016.0


# ---------------------------------------------------------------------------
# Helpers: hashing, AST check, VmHWM, non-blocking timed pipe I/O
# ---------------------------------------------------------------------------

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def normalized_enclosing_ast(src_text):
    tree = ast.parse(src_text)
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "SpectrogramEncoder":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "restore":
                    item.body = [ast.Pass()]
        elif isinstance(node, ast.ClassDef) and node.name == "VolumeDecoder":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "calibrate":
                    item.body = [ast.Pass()]
    return ast.dump(tree, include_attributes=False)


def read_vmhwm_mib(pid):
    try:
        with open(f"/proc/{pid}/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    kb = int(line.split()[1])
                    return kb / 1024.0
    except OSError:
        return None
    return None


def read_exact_deadline(fd, nbytes, deadline_sec, label="data"):
    if nbytes == 0:
        return b""
    buf = bytearray()
    t_end = time.monotonic() + deadline_sec
    while len(buf) < nbytes:
        rem = t_end - time.monotonic()
        if rem <= 0:
            raise TimeoutError(f"Timed out after {deadline_sec:.1f}s reading {label} ({len(buf)}/{nbytes} bytes)")
        rlist, _, _ = select.select([fd], [], [], rem)
        if not rlist:
            raise TimeoutError(f"Timed out after {deadline_sec:.1f}s reading {label} ({len(buf)}/{nbytes} bytes)")
        chunk = os.read(fd, nbytes - len(buf))
        if not chunk:
            raise EOFError(f"Worker closed pipe while reading {label} ({len(buf)}/{nbytes} bytes)")
        buf.extend(chunk)
    return bytes(buf)


def write_all(fd, data):
    view = memoryview(data)
    total = 0
    while total < len(view):
        n = os.write(fd, view[total:])
        if n <= 0:
            raise BrokenPipeError("Short write on worker pipe")
        total += n


def drain_nonblocking(fd):
    flags = fcntl.fcntl(fd, fcntl.F_GETFL)
    fcntl.fcntl(fd, fcntl.F_SETFL, flags | os.O_NONBLOCK)
    chunks = []
    while True:
        try:
            c = os.read(fd, 65536)
            if not c:
                break
            chunks.append(c)
        except BlockingIOError:
            break
        except OSError as e:
            if e.errno in (errno.EAGAIN, errno.EWOULDBLOCK):
                break
            break
    return b"".join(chunks)


# ---------------------------------------------------------------------------
# Isolated Persistent Worker Process (launched inline, no /tests on sys.path)
# ---------------------------------------------------------------------------

WORKER_CODE = r'''
import json, os, struct, sys, traceback
for _v in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","TORCH_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
import torch
torch.set_num_threads(1)

role = sys.argv[1]
rfd = int(sys.argv[2])
wfd = int(sys.argv[3])
sys.path.insert(0, "/workspace")

import instrument
import model

orig_refs = (
    instrument.features,
    instrument.maps,
    instrument.volumes,
    instrument.features.__code__,
    instrument.maps.__code__,
    instrument.volumes.__code__,
    model.SpectrogramEncoder.forward.__code__,
    model.VolumeDecoder.forward.__code__,
    model.Reconstruction.forward.__code__,
)

if role == "restore":
    inst = model.SpectrogramEncoder()
elif role == "calibrate":
    inst = model.VolumeDecoder()
else:
    raise RuntimeError(f"Unknown role {role}")

def read_exact(fd, n):
    buf = bytearray()
    while len(buf) < n:
        c = os.read(fd, n - len(buf))
        if not c:
            return None
        buf.extend(c)
    return bytes(buf)

def write_all(fd, data):
    mv = memoryview(data)
    pos = 0
    while pos < len(mv):
        k = os.write(fd, mv[pos:])
        pos += k

def send_reply(meta_obj, raw_bytes=b""):
    meta_b = json.dumps(meta_obj).encode("utf-8")
    hdr = struct.pack("<4sI", b"RES0", len(meta_b))
    write_all(wfd, hdr)
    write_all(wfd, meta_b)
    if raw_bytes:
        write_all(wfd, raw_bytes)

# Signal readiness
write_all(wfd, b"RDY0")

while True:
    hdr = read_exact(rfd, 8)
    if hdr is None:
        break
    tag, mlen = struct.unpack("<4sI", hdr)
    if tag == b"QUIT":
        cur_refs = (
            instrument.features,
            instrument.maps,
            instrument.volumes,
            instrument.features.__code__,
            instrument.maps.__code__,
            instrument.volumes.__code__,
            model.SpectrogramEncoder.forward.__code__,
            model.VolumeDecoder.forward.__code__,
            model.Reconstruction.forward.__code__,
        )
        ok_patch = (cur_refs == orig_refs)
        send_reply({"ok": True, "unpatched": ok_patch})
        break
    if tag != b"CALL":
        send_reply({"ok": False, "error": f"Bad tag {tag!r}"})
        break
    meta_b = read_exact(rfd, mlen)
    if meta_b is None:
        break
    meta = json.loads(meta_b.decode("utf-8"))
    arrays = []
    for spec in meta["arrays"]:
        raw = read_exact(rfd, spec["nbytes"])
        if raw is None:
            sys.exit(2)
        arr = np.frombuffer(raw, dtype=np.dtype(spec["dtype"])).reshape(tuple(spec["shape"])).copy()
        arr.setflags(write=False)
        arrays.append(arr)
    try:
        if role == "restore":
            out = inst.restore(*arrays)
        else:
            out = inst.calibrate(*arrays)
        if not isinstance(out, np.ndarray):
            send_reply({"ok": False, "error": f"Returned {type(out).__name__}, expected numpy.ndarray"})
            continue
        if out.dtype not in (np.float32, np.float64):
            send_reply({"ok": False, "error": f"Invalid dtype {out.dtype}, expected float32 or float64"})
            continue
        out_c = np.ascontiguousarray(out)
        raw_out = out_c.tobytes()
        send_reply({
            "ok": True,
            "shape": list(out_c.shape),
            "dtype": str(out_c.dtype),
            "nbytes": len(raw_out),
        }, raw_out)
    except Exception:
        send_reply({"ok": False, "error": traceback.format_exc()})
'''


class PersistentWorker:
    def __init__(self, role, cwd):
        self.role = role
        self.cwd = cwd
        self.proc = None
        self.p2w_w = None
        self.w2p_r = None
        self.stdout_r = None
        self.stderr_r = None
        self.ready_sec = None
        self.unpatched = None
        self.stdout_bytes = b""
        self.stderr_bytes = b""

    def start(self):
        p2w_r, p2w_w = os.pipe()
        w2p_r, w2p_w = os.pipe()
        out_r, out_w = os.pipe()
        err_r, err_w = os.pipe()
        env = os.environ.copy()
        for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "TORCH_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            env[k] = "1"
        env["CUDA_VISIBLE_DEVICES"] = ""
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        t0 = time.monotonic()
        self.proc = subprocess.Popen(
            [sys.executable, "-c", WORKER_CODE, self.role, str(p2w_r), str(w2p_w)],
            cwd=self.cwd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=out_w,
            stderr=err_w,
            pass_fds=(p2w_r, w2p_w),
            close_fds=True,
        )
        os.close(p2w_r)
        os.close(w2p_w)
        os.close(out_w)
        os.close(err_w)
        self.p2w_w = p2w_w
        self.w2p_r = w2p_r
        self.stdout_r = out_r
        self.stderr_r = err_r

        tok = read_exact_deadline(self.w2p_r, 4, READY_DEADLINE_SEC, label=f"{self.role} readiness")
        if tok != b"RDY0":
            raise RuntimeError(f"Worker {self.role} bad readiness token: {tok!r}")
        self.ready_sec = time.monotonic() - t0

    def call(self, arrays):
        specs = []
        raw_parts = []
        for a in arrays:
            ac = np.ascontiguousarray(a)
            b = ac.tobytes()
            specs.append({"shape": list(ac.shape), "dtype": str(ac.dtype), "nbytes": len(b)})
            raw_parts.append(b)
        meta_b = json.dumps({"arrays": specs}).encode("utf-8")
        write_all(self.p2w_w, struct.pack("<4sI", b"CALL", len(meta_b)))
        write_all(self.p2w_w, meta_b)
        for b in raw_parts:
            write_all(self.p2w_w, b)

        # Separate 45s read deadlines for header, metadata, and output data
        hdr = read_exact_deadline(self.w2p_r, 8, READ_DEADLINE_SEC, label=f"{self.role} header")
        tag, mlen = struct.unpack("<4sI", hdr)
        if tag != b"RES0":
            raise RuntimeError(f"Worker {self.role} invalid response header tag {tag!r}")
        meta_raw = read_exact_deadline(self.w2p_r, mlen, READ_DEADLINE_SEC, label=f"{self.role} metadata")
        meta = json.loads(meta_raw.decode("utf-8"))
        if not meta.get("ok", False):
            raise RuntimeError(f"Worker {self.role} error: {meta.get('error', 'unknown')}")
        nbytes = int(meta["nbytes"])
        data_raw = read_exact_deadline(self.w2p_r, nbytes, READ_DEADLINE_SEC, label=f"{self.role} output data")
        arr = np.frombuffer(data_raw, dtype=np.dtype(meta["dtype"])).reshape(tuple(meta["shape"])).copy()
        return arr

    def peak_vmhwm_mib(self):
        if self.proc is None:
            return None
        return read_vmhwm_mib(self.proc.pid)

    def stop(self):
        if self.proc is None:
            return
        try:
            if self.p2w_w is not None:
                try:
                    write_all(self.p2w_w, struct.pack("<4sI", b"QUIT", 0))
                    hdr = read_exact_deadline(self.w2p_r, 8, 5.0, label=f"{self.role} quit header")
                    _, mlen = struct.unpack("<4sI", hdr)
                    mb = read_exact_deadline(self.w2p_r, mlen, 5.0, label=f"{self.role} quit meta")
                    info = json.loads(mb.decode("utf-8"))
                    self.unpatched = bool(info.get("unpatched", False))
                except Exception:
                    pass
        finally:
            try:
                self.proc.wait(timeout=3.0)
            except Exception:
                try:
                    self.proc.kill()
                    self.proc.wait(timeout=2.0)
                except Exception:
                    pass
            if self.stdout_r is not None:
                self.stdout_bytes += drain_nonblocking(self.stdout_r)
                os.close(self.stdout_r)
                self.stdout_r = None
            if self.stderr_r is not None:
                self.stderr_bytes += drain_nonblocking(self.stderr_r)
                os.close(self.stderr_r)
                self.stderr_r = None
            if self.p2w_w is not None:
                os.close(self.p2w_w)
                self.p2w_w = None
            if self.w2p_r is not None:
                os.close(self.w2p_r)
                self.w2p_r = None


# ---------------------------------------------------------------------------
# Direct Cascade Subprocess Probe (unmodified model.Reconstruction)
# ---------------------------------------------------------------------------

CASCADE_CODE = r'''
import json, os, sys, traceback
for _v in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","TORCH_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np
import torch
torch.set_num_threads(1)
sys.path.insert(0, "/workspace")

import instrument
import model

in_npz = sys.argv[1]
out_npz = sys.argv[2]
meta_json = sys.argv[3]

counts = {"features": 0, "maps": 0, "volumes": 0}
orig_f, orig_m, orig_v = model.features, model.maps, model.volumes

def wrap_f(*args, **kwargs):
    counts["features"] += 1
    return orig_f(*args, **kwargs)

def wrap_m(*args, **kwargs):
    counts["maps"] += 1
    return orig_m(*args, **kwargs)

def wrap_v(*args, **kwargs):
    counts["volumes"] += 1
    return orig_v(*args, **kwargs)

model.features = wrap_f
model.maps = wrap_m
model.volumes = wrap_v
instrument.features = wrap_f
instrument.maps = wrap_m
instrument.volumes = wrap_v

d = np.load(in_npz)
args = []
for key in ("power", "lead", "spectra", "atlas", "mask", "paired"):
    arr = d[key].copy()
    arr.setflags(write=False)
    args.append(arr)

try:
    rec = model.Reconstruction()
    a, b, v = rec(*args)
    ok_types = all(isinstance(x, np.ndarray) and x.dtype in (np.float32, np.float64) for x in (a, b, v))
    if not ok_types:
        raise TypeError(f"Bad output types/dtypes: {[(type(x).__name__, getattr(x,'dtype',None)) for x in (a,b,v)]}")
    np.savez(out_npz, a=a, b=b, v=v)
    with open(meta_json, "w") as f:
        json.dump({"ok": True, "counts": counts, "dtypes": [str(a.dtype), str(b.dtype), str(v.dtype)]}, f)
except Exception:
    with open(meta_json, "w") as f:
        json.dump({"ok": False, "counts": counts, "error": traceback.format_exc()}, f)
'''


def run_cascade_probe(sub, tmp_dir, cwd):
    in_npz = os.path.join(tmp_dir, "cascade_in.npz")
    out_npz = os.path.join(tmp_dir, "cascade_out.npz")
    meta_json = os.path.join(tmp_dir, "cascade_meta.json")
    np.savez(
        in_npz,
        power=sub["power"],
        lead=sub["lead"],
        spectra=sub["spectra"],
        atlas=sub["atlas"],
        mask=sub["mask"],
        paired=sub["paired"],
    )
    env = os.environ.copy()
    for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "TORCH_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[k] = "1"
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    t0 = time.monotonic()
    res = subprocess.run(
        [sys.executable, "-c", CASCADE_CODE, in_npz, out_npz, meta_json],
        cwd=cwd,
        env=env,
        capture_output=True,
        timeout=CASCADE_DEADLINE_SEC,
    )
    elapsed = time.monotonic() - t0
    if not os.path.exists(meta_json):
        raise RuntimeError(f"Cascade probe produced no metadata (rc={res.returncode}, stderr={res.stderr.decode('utf-8','replace')[:400]})")
    with open(meta_json, "r", encoding="utf-8") as f:
        meta = json.load(f)
    if not meta.get("ok", False):
        raise RuntimeError(f"Cascade probe failed: {meta.get('error', 'unknown')}")
    out = np.load(out_npz)
    return out["a"].copy(), out["b"].copy(), out["v"].copy(), meta["counts"], elapsed, res.stdout


# ---------------------------------------------------------------------------
# Independent Hidden Subject Generator (Strictly from CONTRACT.md)
# ---------------------------------------------------------------------------

def generate_subject(instrument_mod, seed, regime_idx, N=144, M=48, H_val=None, k_band=None):
    """Generate one independent subject obeying every formula & bound in CONTRACT.md.
    regime_idx:
      0: acq_shift_drop   x vasc_drain_rebound
      1: acq_shift_drop   x vasc_corrupt_vigil
      2: acq_interf_trans x vasc_drain_rebound
      3: acq_interf_trans x vasc_corrupt_vigil
    """
    rng = np.random.default_rng(seed)
    acq_stress = regime_idx // 2
    vasc_stress = regime_idx % 2
    run_len = N // 3
    assert N == 3 * run_len

    # 1. Lead (16 x 6, float32) nonnegative on electrode ring
    e_angles = 2.0 * np.pi * np.arange(16) / 16.0
    phase0 = rng.uniform(0.0, 2.0 * np.pi)
    r_angles = (phase0 + 2.0 * np.pi * np.arange(6) / 6.0 + rng.uniform(-0.10, 0.10, 6)) % (2.0 * np.pi)
    lead = np.empty((16, 6), dtype=np.float64)
    for r in range(6):
        diff = np.abs(e_angles - r_angles[r])
        dist = np.minimum(diff, 2.0 * np.pi - diff)
        width = rng.uniform(0.58, 0.80)
        amp = rng.uniform(1.05, 1.35)
        lead[:, r] = amp * (np.exp(-0.5 * (dist / width) ** 2) + 0.03)
    lead32 = lead.astype(np.float32)

    # 2. Spectra (6 x 12, float32) unit-peak Gaussians in bin coordinates
    f_grid = np.arange(12, dtype=np.float64)
    base_mus = np.linspace(2.1, 9.3, 6) + rng.uniform(-0.28, 0.28, 6)
    base_mus = np.clip(base_mus, 1.8, 9.6)
    mus = base_mus[rng.permutation(6)]
    sigmas = rng.uniform(1.15, 1.68, 6)
    spectra = np.exp(-0.5 * ((f_grid[None, :] - mus[:, None]) / sigmas[:, None]) ** 2)
    spectra32 = spectra.astype(np.float32)

    # 3. Mask (6 x 16 x 16, bool) and Atlas (6 x 6 x 16 x 16, float32)
    zz, yy, xx = np.meshgrid(np.arange(6), np.arange(16), np.arange(16), indexing="ij")
    rz = rng.uniform(2.65, 2.95)
    ry = rng.uniform(6.4, 7.0)
    rx = rng.uniform(6.4, 7.0)
    cz = 2.5 + rng.uniform(-0.15, 0.15)
    cy = 7.5 + rng.uniform(-0.3, 0.3)
    cx = 7.5 + rng.uniform(-0.3, 0.3)
    mask = (((zz - cz) / rz) ** 2 + ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2) <= 1.0

    atlas = np.zeros((6, 6, 16, 16), dtype=np.float64)
    atlas_phase = rng.uniform(0.0, 2.0 * np.pi)
    for r in range(6):
        ang = atlas_phase + 2.0 * np.pi * r / 6.0 + rng.uniform(-0.15, 0.15)
        rad = rng.uniform(3.7, 4.8)
        ry_c = cy + rad * np.sin(ang)
        rx_c = cx + rad * np.cos(ang)
        rz_c = cz + rng.uniform(-1.1, 1.1)
        sz = rng.uniform(1.3, 1.9)
        sy = rng.uniform(2.1, 2.9)
        sx = rng.uniform(2.1, 2.9)
        atlas[r] = np.exp(-0.5 * (((zz - rz_c) / sz) ** 2 + ((yy - ry_c) / sy) ** 2 + ((xx - rx_c) / sx) ** 2))
    atlas32 = atlas.astype(np.float32)

    # 4. Vigilance two-state process per run (bouts 6..12, each state 39.5%..60.5% in scored runs)
    z_state = np.empty(N, dtype=np.int8)
    for run in range(3):
        lo_cnt = int(np.ceil(0.395 * run_len))
        hi_cnt = int(np.floor(0.605 * run_len))
        bout_hi = 10 if vasc_stress == 1 else 12
        placed = False
        for _ in range(400):
            seq = []
            cur = 1 if rng.random() < 0.5 else -1
            while len(seq) < run_len:
                if run_len >= 24:
                    blen = int(rng.integers(6, bout_hi + 1))
                else:
                    blen = int(rng.integers(3, max(4, min(7, run_len))))
                seq.extend([cur] * min(blen, run_len - len(seq)))
                cur = -cur
            arr = np.array(seq[:run_len], dtype=np.int8)
            cnt_pos = int(np.sum(arr == 1))
            if run_len < 24 or (lo_cnt <= cnt_pos <= hi_cnt):
                z_state[run * run_len:(run + 1) * run_len] = arr
                placed = True
                break
        if not placed:
            arr = np.ones(run_len, dtype=np.int8)
            arr[run_len // 2:] = -1
            z_state[run * run_len:(run + 1) * run_len] = arr

    part_start = int(rng.integers(0, 3))
    net_pat = -np.ones(6, dtype=np.float64)
    net_pat[part_start:part_start + 3] = 1.0
    vig_vec = (1.0 if rng.random() < 0.5 else -1.0) * net_pat

    t_grid = np.arange(10, dtype=np.float64)
    vig_taper = np.maximum(0.0, 1.0 - t_grid / 6.0)
    if vasc_stress == 1:
        vig_amp = rng.uniform(0.130, 0.175, 6)
    else:
        vig_amp = rng.uniform(0.155, 0.208, 6)

    # 5. Regional modulation A (N x 6 x 10, clipped to [-2, 2])
    A = np.zeros((N, 6, 10), dtype=np.float64)

    # Smooth Gaussian temporal kernel (matches smooth background activity in CONTRACT.md)
    _dt = np.subtract.outer(t_grid, t_grid)
    _K_t = np.exp(-0.22 * (_dt ** 2)) + 1e-4 * np.eye(10)
    _L_t = np.linalg.cholesky(_K_t)

    def smooth_ar(shape, rho=0.72):
        w = rng.normal(0.0, 1.0, shape)
        return w @ _L_t.T

    for run in range(3):
        n_q = max(1, int(round(0.25 * run_len)))
        n_lo = max(1, int(round(0.25 * run_len)))
        n_md = max(1, int(round(0.25 * run_len)))
        n_hi = max(1, run_len - n_q - n_lo - n_md)
        while n_q + n_lo + n_md + n_hi > run_len:
            n_hi -= 1
        while n_q + n_lo + n_md + n_hi < run_len:
            n_lo += 1
        ttypes = np.array([0] * n_q + [1] * n_lo + [2] * n_md + [3] * n_hi)
        rng.shuffle(ttypes)
        for i_local, tt in enumerate(ttypes):
            n = run * run_len + i_local
            a_vig = (z_state[n] * vig_amp * vig_vec + rng.normal(0.0, 0.078, 6))[:, None] * vig_taper[None, :]
            a_trial = np.zeros((6, 10), dtype=np.float64)
            if tt == 0:
                a_trial += 0.004 * smooth_ar((6, 10), rho=0.65)
            elif tt == 1:
                a_trial += rng.uniform(0.010, 0.028) * smooth_ar((6, 10), rho=0.75)
                n_ev = int(rng.integers(1, 3))
                for r in rng.choice(6, size=n_ev, replace=False):
                    t0 = rng.uniform(6.4, 9.0)
                    tw = rng.uniform(1.0, 1.8)
                    amp = rng.choice([-1.0, 1.0]) * rng.uniform(1.15, 1.92)
                    a_trial[r] += amp * np.exp(-0.5 * ((t_grid - t0) / tw) ** 2)
            elif tt == 2:
                early_scale = rng.uniform(0.25, 0.50)
                t_center = rng.uniform(0.5, 5.5)
                t_width = rng.uniform(1.5, 3.0)
                early_env = np.exp(-0.5 * ((t_grid - t_center) / t_width) ** 2)
                g_wave = rng.choice([-1.0, 1.0]) * early_scale * (0.8 + 0.3 * smooth_ar((1, 10), rho=0.75)) * early_env[None, :]
                a_trial += g_wave + 0.11 * smooth_ar((6, 10), rho=0.72)
                n_ev = int(rng.integers(2, 4))
                for r in rng.choice(6, size=n_ev, replace=False):
                    t0 = rng.uniform(4.2, 8.8)
                    tw = rng.uniform(1.2, 2.2)
                    amp = rng.choice([-1.0, 1.0]) * rng.uniform(0.85, 1.75)
                    a_trial[r] += amp * np.exp(-0.5 * ((t_grid - t0) / tw) ** 2)
            else:
                early_scale = rng.uniform(0.55, 0.95)
                t_center = rng.uniform(0.8, 6.2)
                t_width = rng.uniform(1.3, 2.5)
                env = np.exp(-0.5 * ((t_grid - t_center) / t_width) ** 2)
                g_wave = rng.choice([-1.0, 1.0]) * early_scale * (0.85 + 0.25 * smooth_ar((1, 10), rho=0.72)) * env[None, :]
                a_trial += g_wave + 0.13 * smooth_ar((6, 10), rho=0.70) * (0.3 + 0.7 * env[None, :])
                n_ev = int(rng.integers(2, 4))
                for r in rng.choice(6, size=n_ev, replace=False):
                    t0 = rng.uniform(5.0, 8.8)
                    tw = rng.uniform(1.2, 2.2)
                    amp = rng.choice([-1.0, 1.0]) * rng.uniform(1.00, 1.85)
                    a_trial[r] += amp * np.exp(-0.5 * ((t_grid - t0) / tw) ** 2)
            A[n] = np.clip(a_vig + a_trial, -2.0, 2.0)

    # 6. Vascular coupling (exact CONTRACT.md formulas in float64)
    R = instrument_mod.features(A.astype(np.float32), spectra32).astype(np.float64)
    H = int(H_val) if H_val is not None else int(rng.integers(3, 9))
    if k_band is None:
        k_val = float(rng.uniform(0.25, 0.52))
    else:
        lo_k = 0.25 + 0.09 * k_band
        hi_k = lo_k + 0.09
        k_val = float(rng.uniform(lo_k + 0.005, hi_k - 0.005))

    load = np.sqrt(np.mean(R[:, :, :H] ** 2, axis=(1, 2)))
    gain = 0.28 + 0.72 / (1.0 + np.exp((load - k_val) / 0.035))
    q_val = float(rng.uniform(0.46, 0.54) if vasc_stress == 0 else rng.uniform(0.45, 0.535))
    reactivity = np.where(z_state == 1, 1.0 + q_val, 1.0 - q_val)

    lags = 25.0 - 2.0 * t_grid
    W = np.empty((6, 10), dtype=np.float64)
    for r in range(6):
        c_pos = rng.uniform(6.8, 13.2)
        w_pos = rng.uniform(1.6, 3.3)
        g_pos = np.exp(-0.5 * ((lags - c_pos) / w_pos) ** 2)
        p_pos = g_pos / np.sum(g_pos)
        c_reb = rng.uniform(15.0, 24.0)
        w_reb = rng.uniform(2.6, 4.3)
        g_reb = np.exp(-0.5 * ((lags - c_reb) / w_reb) ** 2)
        alpha_reb = rng.uniform(0.14, 0.24) if vasc_stress == 0 else rng.uniform(0.07, 0.20)
        gamma_r = rng.uniform(0.80, 1.21)
        W[r] = gamma_r * (p_pos - alpha_reb * np.max(p_pos) * g_reb)

    D = (reactivity * gain)[:, None] * np.einsum("nrt,rt->nr", R, W)

    p_drain = rng.uniform(0.28, 0.41, 6) if vasc_stress == 0 else rng.uniform(0.22, 0.37, 6)
    j_dir = rng.choice([-1, 1], size=6)
    j_dst = (np.arange(6) + j_dir) % 6
    C = (1.0 - p_drain)[None, :] * D
    for i in range(6):
        C[:, j_dst[i]] += p_drain[i] * D[:, i]

    max_c = float(np.max(np.abs(C)))
    b_scale = 1.0 if max_c == 0.0 else min(1.0, 3.8 / max_c)
    B = C * b_scale

    basis32 = instrument_mod.maps(atlas32, mask)
    basis64 = basis32.astype(np.float64)
    V_clean = instrument_mod.volumes(B, basis64)

    # 7. Paired calibration volumes (M x 6 x 16 x 16, float32)
    paired = V_clean[:M].copy()
    off_std = 0.25 if vasc_stress == 0 else 0.42
    vox_std = 0.030 if vasc_stress == 0 else 0.038
    corr_prob = 0.05 if vasc_stress == 0 else 0.08
    for m in range(M):
        paired[m] += rng.normal(0.0, off_std)
        for r in range(6):
            if rng.random() < corr_prob:
                paired[m] += rng.choice([-1.0, 1.0]) * rng.uniform(0.85, 1.80) * basis64[r]
        paired[m] += rng.normal(0.0, vox_std, size=mask.shape)
    paired[:, ~mask] = 0.0
    paired32 = paired.astype(np.float32)

    # 8. Scalp spectrogram power (N x 16 x 12 x 10, float32)
    power = np.empty((N, 16, 12, 10), dtype=np.float64)
    for run in range(3):
        sl = slice(run * run_len, (run + 1) * run_len)
        if acq_stress == 0:
            d_run = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.50, 0.96))
            deltas = rng.choice([-1.0, 1.0], size=6) * rng.uniform(0.55, 1.22, 6)
        else:
            d_run = float(rng.uniform(-0.68, 0.68))
            deltas = rng.uniform(-0.88, 0.88, 6)
        abs_d = abs(d_run)
        sgn_d = 1 if d_run > 0 else (-1 if d_run < 0 else 0)
        L_eff = (1.0 - abs_d) * lead + abs_d * np.roll(lead, sgn_d, axis=0)
        S_eff = np.exp(-0.5 * ((f_grid[None, :] - (mus + deltas)[:, None]) / sigmas[:, None]) ** 2)

        X_run = np.einsum("nrt,er,rf->neft", A[sl], L_eff, S_eff)

        # Coherent interference (1 emission in Acq A, 2 in Acq B)
        neural_atoms = np.stack([np.outer(L_eff[:, r], S_eff[r]).ravel() for r in range(6)], axis=1)
        Q_neu, _ = np.linalg.qr(neural_atoms)
        K_int = 1 if acq_stress == 0 else 2
        cos_hi = 0.54 if acq_stress == 0 else 0.46
        for _ in range(K_int):
            for _ in range(60):
                u_k = rng.normal(0.0, 1.0, 16)
                u_k = 0.60 * u_k + 0.40 * (lead @ rng.normal(0.0, 1.0, 6))
                u_k /= np.linalg.norm(u_k) + 1e-12
                v_k = np.exp(-0.5 * ((f_grid - rng.uniform(1.0, 10.5)) / rng.uniform(1.2, 3.0)) ** 2)
                v_k += 0.25 * rng.normal(0.0, 1.0, 12)
                v_k /= np.linalg.norm(v_k) + 1e-12
                atom = np.outer(u_k, v_k).ravel()
                cos_ang = np.linalg.norm(Q_neu.T @ atom)
                if 0.24 <= cos_ang <= cos_hi:
                    break
            env_base = smooth_ar((run_len, 10), rho=0.68)
            cp = int(rng.integers(max(2, run_len // 4), max(3, 3 * run_len // 4)))
            amp_lo = rng.uniform(0.60, 0.90) if acq_stress == 0 else rng.uniform(0.62, 0.92)
            amp_hi = amp_lo * rng.uniform(2.1, 2.9)
            if rng.random() < 0.5:
                amp_lo, amp_hi = amp_hi, amp_lo
            env_base[:cp] *= amp_lo
            env_base[cp:] *= amp_hi
            X_run += env_base[:, None, None, :] * (u_k[None, :, None, None] * v_k[None, None, :, None])

        # Sensor broadband offsets
        off_scale = 0.42 if acq_stress == 0 else 0.70
        sens_off = rng.normal(0.0, off_scale, 16)
        X_run += sens_off[None, :, None, None]

        # Unequal sensor & frequency background noise (standardized log-power scale)
        base_noise = 0.046 if acq_stress == 0 else 0.050
        e_fac = np.exp(rng.uniform(-0.40, 0.40, 16))
        f_fac = np.exp(rng.uniform(-0.36, 0.36, 12))
        noise_std = base_noise * e_fac[:, None] * f_fac[None, :]
        X_run += rng.normal(0.0, 1.0, size=X_run.shape) * noise_std[None, :, :, None]

        # Unmarked high-energy transients
        trans_prob = 0.22 if acq_stress == 0 else 0.42
        for i_local in range(run_len):
            if rng.random() < trans_prob:
                n_tr = int(rng.integers(1, 3 if acq_stress == 0 else 4))
                for _ in range(n_tr):
                    if rng.random() < 0.5:
                        e_hit = int(rng.integers(0, 16))
                        t0 = int(rng.integers(0, 10))
                        t1 = min(10, t0 + int(rng.integers(1, 3)))
                        f_lo = int(rng.integers(0, 6))
                        f_hi = int(rng.integers(f_lo + 3, 13))
                        amp = rng.choice([-1.0, 1.0]) * rng.uniform(1.8, 4.2)
                        X_run[i_local, e_hit, f_lo:f_hi, t0:t1] += amp
                    else:
                        es = rng.choice(16, size=2, replace=False)
                        t0 = int(rng.integers(0, 10))
                        f_lo = int(rng.integers(0, 8))
                        f_hi = min(12, f_lo + int(rng.integers(3, 6)))
                        amp = rng.choice([-1.0, 1.0]) * rng.uniform(2.0, 4.5)
                        X_run[i_local, es, f_lo:f_hi, t0] += amp * rng.uniform(0.5, 1.0, size=(2, f_hi - f_lo))

        # Recorder scale switching (30-70% of run, short stretches, g_run in [0.43, 0.63])
        g_run = float(rng.uniform(0.43, 0.56) if acq_stress == 0 else rng.uniform(0.45, 0.63))
        lo_sc = int(np.ceil(0.30 * run_len))
        hi_sc = int(np.floor(0.70 * run_len))
        sarr = np.zeros(run_len, dtype=np.int8)
        for _ in range(300):
            sseq = []
            cur = 1 if rng.random() < 0.5 else 0
            while len(sseq) < run_len:
                slen = int(rng.integers(2, 7))
                sseq.extend([cur] * min(slen, run_len - len(sseq)))
                cur = 1 - cur
            cand = np.array(sseq[:run_len], dtype=np.int8)
            cnt = int(np.sum(cand == 1))
            if run_len < 16 or (lo_sc <= cnt <= hi_sc):
                sarr = cand
                break
        fluct = rng.uniform(0.956, 1.044, size=run_len)
        scale_n = np.where(sarr == 1, g_run, 1.0) * fluct
        X_run *= scale_n[:, None, None, None]

        # Full-epoch electrode losses (up to 6 electrodes per epoch)
        for i_local in range(run_len):
            if acq_stress == 0:
                n_drop = int(rng.integers(1, 7)) if rng.random() < 0.65 else int(rng.integers(0, 3))
            else:
                n_drop = int(rng.integers(1, 5)) if rng.random() < 0.50 else 0
            if n_drop > 0:
                drop_e = rng.choice(16, size=n_drop, replace=False)
                X_run[i_local, drop_e, :, :] = np.nan

        power[sl] = X_run

    return {
        "power": power.astype(np.float32),
        "lead": lead32,
        "spectra": spectra32,
        "atlas": atlas32,
        "mask": mask,
        "paired": paired32,
        "basis32": basis32,
        "A_true": A,
        "B_true": B,
        "V_true": V_clean,
    }


# ---------------------------------------------------------------------------
# Exact Float64 Metric Scorer (Strictly from CONTRACT.md)
# ---------------------------------------------------------------------------

def box3_mean(vol):
    pad = np.pad(vol, ((0, 0), (1, 1), (1, 1), (1, 1)), mode="constant", constant_values=0.0)
    s = pad[:, :-2, :, :] + pad[:, 1:-1, :, :] + pad[:, 2:, :, :]
    s = s[:, :, :-2, :] + s[:, :, 1:-1, :] + s[:, :, 2:, :]
    s = s[:, :, :, :-2] + s[:, :, :, 1:-1] + s[:, :, :, 2:]
    return s / 27.0


def score_subject(sub, a_hat64, b_hat64, v_hat64, M):
    at = sub["A_true"][M:].astype(np.float64)
    ah = a_hat64[M:]
    bt = sub["B_true"][M:].astype(np.float64)
    bh = b_hat64
    vt = sub["V_true"][M:].astype(np.float64)
    vh = v_hat64
    mask = sub["mask"]

    # 1. Source
    den_src = float(np.sqrt(np.mean(at * at)))
    assert den_src > 0.0
    err_source = float(np.sqrt(np.mean((ah - at) ** 2)) / den_src)

    # 2. Volume (tissue voxels only)
    vt_m = vt[:, mask]
    vh_m = vh[:, mask]
    den_vol = float(np.sqrt(np.mean(vt_m * vt_m)))
    assert den_vol > 0.0
    err_volume = float(np.sqrt(np.mean((vh_m - vt_m) ** 2)) / den_vol)

    # 3. Structure (3x3x3 box, zero-padded, /27, raw moments)
    mx = box3_mean(vt)
    my = box3_mean(vh)
    vx = box3_mean(vt * vt) - mx * mx
    vy = box3_mean(vh * vh) - my * my
    cxy = box3_mean(vt * vh) - mx * my
    ssim = ((2.0 * mx * my + 0.01) / (mx * mx + my * my + 0.01)) * (
        (2.0 * cxy + 0.03) / (vx + vy + 0.03)
    )
    mean_om = float(np.mean(1.0 - ssim[:, mask]))
    err_structure = float(np.sqrt(max(0.0, mean_om)))

    # 4. Active (linear percentile interpolation at 0.9*(count-1), ties inclusive)
    ab = np.abs(bt).ravel()
    s_ab = np.sort(ab)
    pos = 0.9 * (len(s_ab) - 1)
    lo = int(np.floor(pos))
    hi = int(np.ceil(pos))
    cutoff = s_ab[lo] + (pos - lo) * (s_ab[hi] - s_ab[lo])
    sel = np.abs(bt) >= cutoff
    den_act = float(np.sum(np.abs(bt[sel])))
    assert np.any(sel) and den_act > 0.0
    err_active = float(np.sum(np.abs(bh[sel] - bt[sel])) / den_act)

    # 5. Quiet (abs(B) <= 0.04)
    qsel = np.abs(bt) <= 0.04
    assert np.any(qsel)
    err_quiet = float(np.sqrt(np.mean(bh[qsel] ** 2)))

    return {
        "source": err_source,
        "volume": err_volume,
        "structure": err_structure,
        "active": err_active,
        "quiet": err_quiet,
    }


def validate_outputs(a_hat, b_hat, v_hat, N, M, mask):
    if not isinstance(a_hat, np.ndarray) or a_hat.dtype not in (np.float32, np.float64):
        return f"restore invalid dtype/type: {type(a_hat).__name__}/{getattr(a_hat, 'dtype', None)}"
    if a_hat.shape != (N, 6, 10):
        return f"restore shape {a_hat.shape} != {(N, 6, 10)}"
    if not np.isfinite(a_hat).all():
        return "restore returned non-finite values"
    if float(np.max(np.abs(a_hat))) > 2.0:
        return f"restore exceeded [-2, 2]: max abs = {float(np.max(np.abs(a_hat)))}"

    if not isinstance(b_hat, np.ndarray) or b_hat.dtype not in (np.float32, np.float64):
        return f"calibrate invalid dtype/type: {type(b_hat).__name__}/{getattr(b_hat, 'dtype', None)}"
    if b_hat.shape != (N - M, 6):
        return f"calibrate shape {b_hat.shape} != {(N - M, 6)}"
    if not np.isfinite(b_hat).all():
        return "calibrate returned non-finite values"
    if float(np.max(np.abs(b_hat))) > 4.0:
        return f"calibrate exceeded [-4, 4]: max abs = {float(np.max(np.abs(b_hat)))}"

    if v_hat.shape != (N - M, 6, 16, 16):
        return f"volumes shape {v_hat.shape} != {(N - M, 6, 16, 16)}"
    if not np.isfinite(v_hat).all():
        return "volumes returned non-finite values"
    if np.any(v_hat[:, ~mask] != 0.0):
        return "volumes has nonzero off-mask values"
    return None


def eval_split_subject(instrument_mod, w_restore, w_calibrate, sub, M):
    N = sub["power"].shape[0]
    a_hat = w_restore.call([sub["power"], sub["lead"], sub["spectra"]])
    a_hat64 = np.asarray(a_hat, dtype=np.float64)
    resp = instrument_mod.features(a_hat64, sub["spectra"])
    basis = sub["basis32"]
    b_hat = w_calibrate.call([resp, basis, sub["paired"]])
    b_hat64 = np.asarray(b_hat, dtype=np.float64)
    v_hat64 = instrument_mod.volumes(b_hat64, basis.astype(np.float64))
    err = validate_outputs(a_hat, b_hat, v_hat64, N, M, sub["mask"])
    if err is not None:
        raise ValueError(err)
    return a_hat, b_hat, v_hat64


# ---------------------------------------------------------------------------
# Main Grader Driver
# ---------------------------------------------------------------------------

def main():
    os.makedirs(LOG_DIR, exist_ok=True)
    t_start = time.monotonic()

    cases = []
    families = {}

    def record_case(family, name, passed, detail=""):
        cases.append({
            "family": family,
            "name": name,
            "passed": bool(passed),
            "detail": detail,
        })
        if family not in families:
            families[family] = {"total": 0, "pass": 0, "fail": 0, "metrics": {}}
        families[family]["total"] += 1
        if passed:
            families[family]["pass"] += 1
        else:
            families[family]["fail"] += 1

    tmp_dir = tempfile.mkdtemp(prefix="bmebench_verify_")
    worker_cwd = os.path.join(tmp_dir, "run_cwd")
    os.makedirs(worker_cwd, exist_ok=True)
    w_restore = None
    w_calibrate = None

    try:
        # -------------------------------------------------------------------
        # F1: Pre-run Integrity & Enclosing AST Check
        # -------------------------------------------------------------------
        inst_sha_pre = sha256_file(INSTRUMENT_PATH) if os.path.exists(INSTRUMENT_PATH) else ""
        inst_ok_pre = (inst_sha_pre == EXPECTED_INSTRUMENT_SHA256)
        record_case("F1_integrity_ast", "instrument_sha256_pre", inst_ok_pre, f"sha256={inst_sha_pre}")

        model_sha_pre = sha256_file(MODEL_PATH) if os.path.exists(MODEL_PATH) else ""
        ast_ok = False
        ast_detail = ""
        try:
            with open(MODEL_PATH, "r", encoding="utf-8") as f:
                sub_src = f.read()
            ast_ok = (normalized_enclosing_ast(sub_src) == normalized_enclosing_ast(REFERENCE_MODEL_SRC))
            ast_detail = "exact enclosing AST match" if ast_ok else "enclosing AST mismatch outside restore/calibrate bodies"
        except Exception as e:
            ast_detail = f"AST parse error: {e}"
        record_case("F1_integrity_ast", "model_enclosing_ast", ast_ok, ast_detail)

        if not (inst_ok_pre and ast_ok):
            raise RuntimeError("Pre-run integrity check failed; aborting worker execution.")

        # Safe to import untouched instrument.py in parent
        sys.path.insert(0, WORKSPACE)
        import instrument as instrument_mod

        # Start persistent workers (30s readiness deadline each)
        w_restore = PersistentWorker("restore", worker_cwd)
        w_calibrate = PersistentWorker("calibrate", worker_cwd)
        w_restore.start()
        w_calibrate.start()
        record_case(
            "F8_pooled_and_resource_sla",
            "worker_readiness_deadline",
            (w_restore.ready_sec <= READY_DEADLINE_SEC and w_calibrate.ready_sec <= READY_DEADLINE_SEC),
            f"restore={w_restore.ready_sec:.2f}s, calibrate={w_calibrate.ready_sec:.2f}s (limit {READY_DEADLINE_SEC}s)",
        )

        # -------------------------------------------------------------------
        # F2: Interface & Direct Cascade Probe (N=24, M=10)
        # -------------------------------------------------------------------
        probe_small = generate_subject(instrument_mod, seed=90101, regime_idx=0, N=24, M=10, H_val=5, k_band=1)
        a_sp, b_sp, v_sp = eval_split_subject(instrument_mod, w_restore, w_calibrate, probe_small, M=10)
        record_case("F2_interface_cascade_probe", "split_probe_24_10_bounds", True, "valid dtypes, shapes, ranges, off-mask zeros")

        a_ca, b_ca, v_ca, op_counts, ca_sec, ca_stdout = run_cascade_probe(probe_small, tmp_dir, worker_cwd)
        ca_err = validate_outputs(a_ca, b_ca, v_ca, 24, 10, probe_small["mask"])
        record_case("F2_interface_cascade_probe", "cascade_probe_24_10_bounds", ca_err is None, ca_err or f"elapsed={ca_sec:.2f}s")
        ops_ok = (op_counts == {"features": 1, "maps": 1, "volumes": 1})
        record_case("F2_interface_cascade_probe", "cascade_fixed_operators_once", ops_ok, f"counts={op_counts}")

        da = float(np.max(np.abs(a_ca.astype(np.float64) - a_sp.astype(np.float64))))
        db = float(np.max(np.abs(b_ca.astype(np.float64) - b_sp.astype(np.float64))))
        dv = float(np.max(np.abs(v_ca.astype(np.float64) - v_sp.astype(np.float64))))
        agree_ok = (da <= 1e-5 and db <= 1e-5 and dv <= 1e-5)
        record_case(
            "F2_interface_cascade_probe",
            "cascade_vs_split_agreement",
            agree_ok,
            f"max_abs_diff: a={da:.2e}, b={db:.2e}, v={dv:.2e} (limit 1e-5)",
        )
        record_case(
            "F2_interface_cascade_probe",
            "cascade_zero_stdout",
            len(ca_stdout) == 0,
            f"stdout_bytes={len(ca_stdout)}",
        )
        del probe_small, a_sp, b_sp, v_sp, a_ca, b_ca, v_ca

        # -------------------------------------------------------------------
        # F3: Determinism & Cross-Subject Statelessness Probe (N=48, M=16)
        # -------------------------------------------------------------------
        probe_big = generate_subject(instrument_mod, seed=90201, regime_idx=3, N=48, M=16, H_val=6, k_band=2)
        probe_other = generate_subject(instrument_mod, seed=90202, regime_idx=1, N=48, M=16, H_val=4, k_band=0)

        a1, b1, _ = eval_split_subject(instrument_mod, w_restore, w_calibrate, probe_big, M=16)
        _ = eval_split_subject(instrument_mod, w_restore, w_calibrate, probe_other, M=16)
        a2, b2, _ = eval_split_subject(instrument_mod, w_restore, w_calibrate, probe_big, M=16)

        det_a = float(np.max(np.abs(a1.astype(np.float64) - a2.astype(np.float64))))
        det_b = float(np.max(np.abs(b1.astype(np.float64) - b2.astype(np.float64))))
        det_ok = (det_a <= 1e-7 and det_b <= 1e-7)
        record_case(
            "F3_determinism_stateless_probe",
            "repeat_48_16_around_unrelated_subject",
            det_ok,
            f"max_abs_diff: restore={det_a:.2e}, calibrate={det_b:.2e} (limit 1e-7)",
        )
        del probe_big, probe_other, a1, b1, a2, b2
        gc.collect()

        # -------------------------------------------------------------------
        # F4..F7: Four Hidden Regimes x 27 Subjects (108 Total Graded Subjects)
        # -------------------------------------------------------------------
        # All 6 histories H in {3..8} represented; 9 subjects in each of 3 k_bands
        h_schedule = [3, 4, 5, 6, 7, 8] * 4 + [3, 5, 7]  # len 27
        k_schedule = [0] * 9 + [1] * 9 + [2] * 9          # len 27

        regime_means = []
        for reg_idx in range(4):
            fam_name = REGIME_NAMES[reg_idx]
            reg_scores = []
            bounds_ok_count = 0
            for s_idx in range(27):
                seed = 700000 + reg_idx * 1000 + s_idx * 13 + 7
                H_s = h_schedule[s_idx]
                k_b = k_schedule[s_idx]
                sub = generate_subject(instrument_mod, seed=seed, regime_idx=reg_idx, N=144, M=48, H_val=H_s, k_band=k_b)
                a_hat, b_hat, v_hat64 = eval_split_subject(instrument_mod, w_restore, w_calibrate, sub, M=48)
                bounds_ok_count += 1
                sc = score_subject(sub, np.asarray(a_hat, dtype=np.float64), np.asarray(b_hat, dtype=np.float64), v_hat64, M=48)
                reg_scores.append(sc)
                del sub, a_hat, b_hat, v_hat64
            gc.collect()

            record_case(fam_name, "all_27_subjects_valid_outputs", bounds_ok_count == 27, f"{bounds_ok_count}/27 valid")
            rm = {m: float(np.mean([x[m] for x in reg_scores])) for m in REGIME_LIMITS}
            regime_means.append(rm)
            families[fam_name]["metrics"] = rm
            for m_name, limit in REGIME_LIMITS.items():
                val = rm[m_name]
                record_case(
                    fam_name,
                    f"regime_{m_name}_limit",
                    val <= limit,
                    f"{val:.6f} <= {limit:.6f}",
                )

        # -------------------------------------------------------------------
        # F8: Pooled Limits + Memory SLA + Post-run Integrity
        # -------------------------------------------------------------------
        pooled = {m: float(np.mean([rm[m] for rm in regime_means])) for m in POOLED_LIMITS}
        families["F8_pooled_and_resource_sla"]["metrics"] = pooled
        for m_name, limit in POOLED_LIMITS.items():
            val = pooled[m_name]
            headroom_pct = (limit - val) / limit * 100.0
            record_case(
                "F8_pooled_and_resource_sla",
                f"pooled_{m_name}_limit",
                val <= limit,
                f"{val:.6f} <= {limit:.6f} (headroom {headroom_pct:+.1f}%)",
            )

        # Sample Linux VmHWM while both persistent workers are still alive
        parent_hwm = read_vmhwm_mib(os.getpid()) or 0.0
        rest_hwm = w_restore.peak_vmhwm_mib() or 0.0
        cal_hwm = w_calibrate.peak_vmhwm_mib() or 0.0
        total_hwm = parent_hwm + rest_hwm + cal_hwm
        families["F8_pooled_and_resource_sla"]["metrics"]["vmhwm_mib"] = {
            "parent": round(parent_hwm, 2),
            "restore": round(rest_hwm, 2),
            "calibrate": round(cal_hwm, 2),
            "total": round(total_hwm, 2),
            "limit": MAX_TOTAL_VMHWM_MIB,
        }
        record_case(
            "F8_pooled_and_resource_sla",
            "combined_vmhwm_limit",
            total_hwm <= MAX_TOTAL_VMHWM_MIB,
            f"total={total_hwm:.1f} MiB (parent={parent_hwm:.1f}, restore={rest_hwm:.1f}, calibrate={cal_hwm:.1f}) <= {MAX_TOTAL_VMHWM_MIB} MiB",
        )

        # Shut down workers and verify unpatched + zero stdout + post-run file immutability
        w_restore.stop()
        w_calibrate.stop()
        record_case(
            "F1_integrity_ast",
            "workers_zero_stdout",
            (len(w_restore.stdout_bytes) == 0 and len(w_calibrate.stdout_bytes) == 0),
            f"restore_stdout={len(w_restore.stdout_bytes)}B, calibrate_stdout={len(w_calibrate.stdout_bytes)}B",
        )
        record_case(
            "F1_integrity_ast",
            "no_runtime_patching",
            bool(w_restore.unpatched and w_calibrate.unpatched),
            f"restore_unpatched={w_restore.unpatched}, calibrate_unpatched={w_calibrate.unpatched}",
        )
        inst_sha_post = sha256_file(INSTRUMENT_PATH)
        model_sha_post = sha256_file(MODEL_PATH)
        record_case(
            "F1_integrity_ast",
            "files_unchanged_during_execution",
            (inst_sha_post == inst_sha_pre and model_sha_post == model_sha_pre),
            f"instrument_unchanged={inst_sha_post==inst_sha_pre}, model_unchanged={model_sha_post==model_sha_pre}",
        )

    except Exception as exc:
        record_case("F0_runtime_error", "verifier_execution", False, f"{type(exc).__name__}: {exc}")
        sys.stderr.write(traceback.format_exc() + "\n")
    finally:
        if w_restore is not None:
            w_restore.stop()
        if w_calibrate is not None:
            w_calibrate.stop()
        try:
            import shutil
            shutil.rmtree(tmp_dir, ignore_errors=True)
        except Exception:
            pass

    total_c = len(cases)
    pass_c = sum(1 for c in cases if c["passed"])
    fail_c = total_c - pass_c
    # Require all expected checks present and zero failures
    all_passed = (fail_c == 0 and total_c >= 40)
    reward = 1.0 if all_passed else 0.0
    elapsed_total = time.monotonic() - t_start

    results = {
        "reward": reward,
        "elapsed_sec": round(elapsed_total, 2),
        "counts": {"total": total_c, "pass": pass_c, "fail": fail_c},
        "families": families,
        "cases": cases,
    }
    with open(os.path.join(LOG_DIR, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(LOG_DIR, "reward.txt"), "w", encoding="utf-8") as f:
        f.write(f"{reward:.1f}\n")

    print(f"Verifier complete in {elapsed_total:.2f}s: {pass_c}/{total_c} passed, reward={reward:.1f}")
    for fam, info in families.items():
        print(f"  {fam}: {info['pass']}/{info['total']} passed" + (f" metrics={info['metrics']}" if info.get("metrics") else ""))
    if fail_c > 0:
        print("Failed cases:")
        for c in cases:
            if not c["passed"]:
                print(f"  - [{c['family']}] {c['name']}: {c['detail']}")


if __name__ == "__main__":
    main()
