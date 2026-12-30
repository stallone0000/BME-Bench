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
    w = np.column_stack([read * 43 * burst * pressure,
                         tail * 6 * (.04*n/tail.sum())**.25,
                         119. * min(1., .90 + 3*tail.sum()/n) * ((tail == 4) | (np.arange(n)%32 == 31))])
    codes = quantize(stream, w)
    if n >= 128 and read.any():
        # A whole pair is indivisible at selection time. Compare alternative
        # prices on the same six complete trajectories, never splicing time.
        def measure(codes):
            u = np.stack([codes//2, codes*.5], axis=1)
            e = (u-stream[:,None,:,0])[...,None]*stream[:,None,:,4:7]
            for t in range(1,n):
                e[t] += stream[t,:,1:4]*e[t-1]
            r = np.sum(stream[:,:,7:]*e[:,1], axis=-1).reshape(n,6,2)
            z = r.sum(-1)/np.sqrt(2.)
            for t in range(1,n):
                z[t] += .985*z[t-1]
            m = (r[read]+.65*z[read,:,None])**2
            check = w[:,2]>0
            switch = (e[check,0]-e[check,1]).reshape(-1,6,6)**2
            energy = (e**2).reshape(n,2,6,6).sum(-1)
            hand = tail @ (energy.sum(1)+z*z) / (tail.sum()*13)
            def cache(first, plane):
                idx = np.arange(first,n,16)
                output = (e[idx-16,plane]*stream[idx,:,7:]).sum(-1)
                return (output.reshape(-1,6,2)**2).mean((0,2))
            return np.column_stack([m.mean((0,2)),hand,switch.mean((0,2)),
                                    (z*z).mean(0),cache(27,0),cache(35,1)])
        targets = [.057,.049,.00765,.076,.000158,.000124]
        first = measure(codes)/targets
        adjustment = np.clip(first.mean(0), .8, 1.25)**[1.8,1.8,1.3,2.,1.3,1.3]
        other = quantize(stream, w*adjustment[:3], adjustment[3:])
        second = measure(other)/targets
        masks = (np.arange(64)[:,None] >> np.arange(6)) & 1
        ratios = first.mean(0) + masks @ (second-first) / 6
        loss = (np.maximum(0.,ratios-1)**2).sum(1) + .002*ratios.sum(1)
        loss += 2*np.maximum(0.,ratios.max(1)-1.025)**2
        keep = masks[loss.argmin()].repeat(2).astype(bool)
        codes[:,keep] = other[:,keep]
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


def quantize(stream, weights, factors=(1.,1.,1.)):
    import ctypes as ct
    from pathlib import Path
    from concurrent.futures import ThreadPoolExecutor
    fn = ct.CDLL(str(Path(__file__).with_name('kernel.so'))).quantize
    fn.argtypes = [ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_void_p]
    fn.restype = None
    weights = np.column_stack([weights,np.broadcast_to(factors,(len(stream),3))])
    def solve(j):
        pair = np.ascontiguousarray(stream[:, j:j+2])
        result = np.empty((len(pair), 2), np.int8)
        fn(len(pair), pair.ctypes.data, weights.ctypes.data, result.ctypes.data)
        return result
    with ThreadPoolExecutor(2) as pool:
        return np.column_stack(list(pool.map(solve, range(0,LANES,2))))
PY
g++ -O3 -std=c++17 -fPIC -shared /solution/kernel.cpp -o kernel.so
