#!/bin/bash
set -eu
cd /workspace/core
g++ -O3 -march=native -std=c++17 -fopenmp -shared -fPIC /solution/kernel.cpp -o tuned_controls_r2.so
sed -i '/^def pack(/q' fim.py
cat >>fim.py <<'PACK'

    from .utils import tokenizer
    raw_list = tokenizer(rows, concatenate=False)
    flat, tuples, windows, cur = [], [], {}, 0
    for r_tok, r_spans in zip(raw_list, spans):
        arr = r_tok.tolist()
        start, end = cur, cur + len(arr)
        flat.extend(arr)
        tuples.append((start, end))
        windows[start] = [(start + 1 + int(a), start + 1 + int(b)) for a, b in r_spans]
        cur = end
    batch = SpanBatch(max_patches=5, add_position_ids=True)
    batch.windows = windows
    out_ids, out_pos = batch.apply(flat, tuples)
    return np.ascontiguousarray(out_ids, dtype=np.int64), np.ascontiguousarray(out_pos, dtype=np.int64)
PACK
sed -i '/^def compress(/q' modules.py
cat >>modules.py <<'COMPRESS'

    import ctypes, pathlib
    sig = np.ascontiguousarray(calibrate(ids, positions, key), dtype=np.float64)
    N = int(sig.shape[0])
    n_tiles = (N + 31) // 32
    out = np.zeros(n_tiles * LANES * 19, dtype=np.uint8)
    is_K = np.zeros(N, dtype=np.uint8)
    is_M = np.zeros(N, dtype=np.uint8)
    h_w = np.zeros(N, dtype=np.float64)
    cs_arr = np.flatnonzero(ids == 0)
    ce_arr = np.empty(len(cs_arr), dtype=np.int64)
    if len(cs_arr) > 1: ce_arr[:-1] = cs_arr[1:] - 1
    ce_arr[-1] = N - 1
    for tau in range(n_tiles): is_K[min(32 * tau + 31, N - 1)] = 1
    for cs, ce in zip(cs_arr, ce_arr):
        is_K[ce] = 1
        h_w[ce] = 4.0
        lo = max(int(cs), int(ce) - 3)
        if lo < int(ce): h_w[lo:int(ce)] = 1.0
        eos_pos = np.flatnonzero(ids[cs:ce + 1] == 2)
        if len(eos_pos) > 0:
            e = int(cs) + int(eos_pos[0])
            for t in range(e + 1, int(ce) + 1):
                if 4 <= ids[t] <= 28: is_M[t - 1] = 1
    lib = ctypes.CDLL(str(pathlib.Path(__file__).resolve().parent / "tuned_controls_r2.so"))
    
    fn = lib.run_alt_pair_clean
    fn.argtypes = [ctypes.c_int]+[ctypes.c_void_p]*4+[ctypes.c_int]*2+[ctypes.c_double]*6+[ctypes.c_void_p]
    fn.restype = None
    fn(N, sig.ctypes.data, is_K.ctypes.data, is_M.ctypes.data, h_w.ctypes.data,
       384, 2, 34., 4200., 2800., 0.85, 13., 2.5, out.ctypes.data)

    return out.tobytes()
COMPRESS
