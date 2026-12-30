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
    # Greedily maximize local squared-error reduction under both port limits.
    x=stream[:,:,0]
    codes=(2*np.rint(x)).astype(np.int8)
    gain=np.abs(x-np.rint(x))-.25
    for pair in range(6):
        capacity=np.zeros(n,dtype=int)
        records=np.zeros((tiles,2),dtype=int)
        scores=gain[:,2*pair:2*pair+2].ravel()
        for i in np.argsort(-scores):
            if scores[i]<=0: break
            t,l=divmod(i,2)
            if records[t//32,l]>=4 or capacity[t:t+8].max()>=2: continue
            capacity[t:t+8]+=1
            records[t//32,l]+=1
            codes[t,2*pair+l]=int(np.floor(x[t,2*pair+l]))*2+1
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
