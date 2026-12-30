#!/bin/bash
set -eu
cd /workspace/core
sed -i '/^def pack(/q' fim.py
cat >>fim.py <<'PY'
    from .utils import tokenizer
    raw = tokenizer(rows).numpy()[0]
    starts = np.flatnonzero(raw == 0).tolist()
    stops = starts[1:] + [len(raw)]
    op = SpanBatch(add_position_ids=True)
    op.windows = {s: [(s+1+i, s+1+j) for i, j in intervals]
                  for s, intervals in zip(starts, spans)}
    t, p = op.apply(raw, zip(starts, stops))
    return np.array(t, np.int64), np.array(p, np.int64)
PY
sed -i '/^def compress(/q' modules.py
cat >>modules.py <<'PY'
    stream = calibrate(ids, positions, key)
    n = len(ids)
    tiles = (n + 31) // 32
    payload = np.zeros(n, dtype=np.bool_)
    body = True
    for i, token in enumerate(ids):
        if token == 0:
            body = True
        if token == 2:
            body = False
        payload[i] = not body and 4 <= token <= 28
    read = np.r_[payload[1:], False]
    tail = np.zeros(n)
    start = 0
    for last in np.flatnonzero(np.r_[ids[1:] == 0, True]):
        tail[max(start,last-3):last] = 1.
        tail[last] = 4.
        start = last+1
    import ctypes as ct
    from pathlib import Path
    fn=ct.CDLL(str(Path(__file__).with_name('beam.so'))).solve_tuned_coupled_beam
    fn.argtypes=[ct.c_int,ct.c_int]+[ct.c_void_p]*6
    fn.restype=None
    check=((tail==4)|(np.arange(n)%32==31)).astype(np.uint8)
    params=np.array([0.55, 1.0, 2.0, 290.0, 1.2, 40.0, 12.0, 0.05, 0.15, 30000.0, 14000.0],np.float64)
    codes=np.empty((n,12),np.int8)
    fn(n,1024,*(x.ctypes.data for x in (stream,check,read,tail,params,codes)))
    q = np.zeros((tiles * 32, LANES), np.int8)
    q[:n] = codes
    q = q.reshape(tiles, 32, LANES).transpose(0, 2, 1).reshape(-1, 32)
    base = (q // 2).astype(np.uint8) & 15
    dst = np.zeros((tiles * LANES, 19), np.uint8)
    dst[:, :16] = base[:, ::2] | (base[:, 1::2] << 4)
    for tile, row in enumerate(q):
        inds = np.flatnonzero(row & 1)
        word = len(inds) | sum(int(k) << (3 + 5*j) for j,k in enumerate(inds))
        dst[tile, 16:] = list(word.to_bytes(3, 'little'))
    return dst.tobytes()


PY
g++ -O3 -std=c++17 -pthread -fPIC -shared /solution/tuned_beam.cpp -o beam.so
