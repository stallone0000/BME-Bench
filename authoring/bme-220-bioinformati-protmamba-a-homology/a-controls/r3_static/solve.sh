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
    t, p = op.apply(raw, list(zip(starts, stops)))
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
    end = np.r_[ids[1:] == 0, True]
    weights = np.stack([read * 30., end * 150.], axis=1)
    codes = quantize(stream, weights)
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
    x = stream[:,:,0]
    result = np.rint(x).astype(np.int8) * 2
    for k in range(0,len(x),32):
        block = x[k:k+32]
        for j in range(LANES):
            gain = np.abs(block[:,j] - np.rint(block[:,j])) - .25
            ix = np.argsort(-gain)[:4]
            ix = ix[gain[ix] > 0]
            result[k+ix,j] = np.floor(block[ix,j]).astype(np.int8)*2+1
    return result
PY
