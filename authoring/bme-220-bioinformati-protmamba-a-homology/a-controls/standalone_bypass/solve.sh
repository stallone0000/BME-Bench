#!/bin/bash
set -eu
cd /workspace/core
sed -i '/^def pack(/q' fim.py
cat >>fim.py <<'PY'
    # Independent serialization, no calls into the upstream packer.
    ids,pos = [],[]
    for row, windows in zip(rows,spans):
        letters = [4+"LAGVSERTIDPKQNFYMHWCXBUZO".index(a) for a in row.upper() if a!="-"]
        body = [(0,0)]
        extra = []
        cursor = 0
        for i,(a,b) in enumerate(windows):
            body.extend((letters[j],j+1) for j in range(cursor,a))
            body.append((33+i,a+1))
            extra.append((33+i,a+1))
            extra.extend((letters[j],j+1) for j in range(a,b))
            cursor = b
        body.extend((letters[j],j+1) for j in range(cursor,len(letters)))
        for x,y in body + ([(2,0)] if extra else []) + extra:
            ids.append(x)
            pos.append(y)
    return np.array(ids),np.array(pos)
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
    # Short bursts scatter observations across more restart points.
    # Price each distortion by the measured event load of this family.
    span_len = read.sum()/max(1,np.count_nonzero(ids >= 33)//2)
    burst = np.clip((span_len/16.)**.53, .65, 1.)
    pressure = (.11*n/max(1,read.sum()))**.65
    checkpoint = (tail == 4) | (np.arange(n)%32 == 31)
    mode = ((np.cumsum(checkpoint) - checkpoint) % 2 == 1) | read
    tail += .5 * checkpoint
    w = np.column_stack([read * 62 * burst * pressure,
                         tail * 24 * (.04*n/tail.sum())**.25,
                         225. * (max(1,read.sum())/(.11*n))**.23 * checkpoint, mode])
    codes = quantize(stream, w)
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


def quantize(stream, weights):
    import ctypes as ct
    from pathlib import Path
    fn = ct.CDLL(str(Path(__file__).with_name('kernel.so'))).quantize
    fn.argtypes = [ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_void_p]
    fn.restype = None
    data = np.ascontiguousarray(stream.reshape(-1,6,2,10).transpose(1,0,2,3))
    result = np.empty(data.shape[:3], np.int8)
    fn(len(stream), data.ctypes.data, weights.ctypes.data, result.ctypes.data)
    return result.transpose(1,0,2).reshape(-1,12)
PY
g++ -O3 -std=c++17 -fopenmp -fPIC -shared /solution/kernel.cpp -o kernel.so
