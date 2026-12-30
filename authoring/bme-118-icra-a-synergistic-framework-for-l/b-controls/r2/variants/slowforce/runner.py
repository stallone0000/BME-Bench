"""Unprivileged candidate host. Speaks a fixed binary protocol on private descriptors."""
import os
import struct
import sys
import traceback

_IN = os.fdopen(os.dup(0), 'rb', buffering=0)
_OUT = os.fdopen(os.dup(1), 'wb', buffering=0)
_null = os.open(os.devnull, os.O_RDWR)
os.dup2(_null, 0)
os.dup2(2, 1)
sys.stdout = sys.stderr
sys.path.insert(0, os.getcwd())

import numpy as np  # noqa: E402

RUN_N = 9 + 1 + 126 + 126
FRAME_N = 1 + 9 + 9 + 9 + 93 + 3 + 8 + 3 + 6


def _read(n):
    buf = b''
    while len(buf) < n:
        chunk = _IN.read(n - len(buf))
        if not chunk:
            raise SystemExit(0)
        buf += chunk
    return buf


def _send(tag, payload=b''):
    _OUT.write(tag + struct.pack('<I', len(payload)) + payload)


def _fail(msg):
    _send(b'E', msg.encode('utf-8', 'replace')[:4000])


def _ro(a):
    a = np.array(a, dtype=np.float64)
    a.setflags(write=False)
    return a


def _check(x, shape, what):
    a = np.asarray(x)
    if a.dtype.kind not in 'iuf':
        raise ValueError(f'{what}: dtype {a.dtype} is not integer or floating')
    if a.shape != shape:
        raise ValueError(f'{what}: shape {a.shape} != {shape}')
    a = a.astype(np.float64)
    if not np.isfinite(a).all():
        raise ValueError(f'{what}: non-finite values')
    return a


def main():
    imported = None
    try:
        from wbc.cosserat import CosseratRobot
        from wbc.control_node import Controller
        from wbc.runtime import Frame
        imported = True
    except BaseException:
        err = traceback.format_exc(limit=4)
    calls = []
    if imported:
        orig = Controller.advance

        def advance(self, frame, body, drive):
            calls.append((frame, body, np.array(drive, dtype=np.float64, copy=True)))
            return orig(self, frame, body, drive)
        Controller.advance = advance
    robot = ctrl = None
    const = None
    while True:
        tag = _read(1)
        if tag == b'Q':
            return
        if tag == b'R':
            v = np.frombuffer(_read(8 * RUN_N), '<f8')
            const = (_ro(v[:9]), float(v[9]), _ro(v[10:136].reshape(14, 9)), _ro(v[136:].reshape(14, 3, 3)))
            if not imported:
                _fail('import failed: ' + err)
                continue
            try:
                robot = CosseratRobot.real()
                ctrl = Controller(robot)
                _send(b'K')
            except BaseException:
                _fail('construction failed: ' + traceback.format_exc(limit=4))
            continue
        v = np.frombuffer(_read(8 * FRAME_N), '<f8')
        if not imported or ctrl is None:
            _fail('no controller')
            continue
        try:
            o = 1
            k = int(v[0])
            cmd = _ro(v[o:o + 9]); o += 9
            enc = _ro(v[o:o + 9]); o += 9
            mk = _ro(v[o:o + 9].reshape(3, 3)); o += 9
            prior = _ro(v[o:o + 93].reshape(31, 3)); o += 93
            goal = v[o:o + 3]; o += 3
            zone = v[o:o + 8].reshape(2, 4); o += 8
            axis = _ro(v[o:o + 3]); o += 3
            sleeves = _ro(v[o:o + 6].reshape(2, 3)); o += 6
            frame = Frame(k, cmd, enc, const[0], const[1], mk, prior, _ro(np.tile(goal, (14, 1))),
                          _ro(np.tile(zone, (14, 1, 1))), const[2], const[3], axis, sleeves)
            corr = _check(robot.observe(frame), (31, 3), 'observe')
            body = frame.prior + corr
            keep = body.copy()
            del calls[:]
            trim = _check(ctrl.forward(frame, body), (9,), 'forward')
            if len(calls) != 1:
                raise ValueError(f'advance called {len(calls)} times')
            f2, b2, drv = calls[0]
            del calls[:]
            flags = [float(f2 is frame), float(isinstance(b2, np.ndarray) and b2.shape == (31, 3)
                                               and np.array_equal(b2, keep)), float(np.array_equal(body, keep))]
            if drv.shape != (9,):
                raise ValueError('advance drive shape')
            _send(b'O', np.concatenate([corr.ravel(), trim, drv, flags]).astype('<f8').tobytes())
        except BaseException:
            _fail(traceback.format_exc(limit=6))


main()
