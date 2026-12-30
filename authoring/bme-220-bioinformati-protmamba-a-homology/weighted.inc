

def quantize(stream, weights, price):
    import ctypes
    from pathlib import Path
    native = ctypes.CDLL(str(Path(__file__).with_name('kernel.so')))
    fn = native.quantize
    fn.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    fn.restype = None
    q = np.empty(stream.shape[:2], np.int8)
    def solve(j):
        lane = np.ascontiguousarray(stream[:, j])
        result = np.empty(len(lane), np.int8)
        fn(len(lane), lane.ctypes.data, weights.ctypes.data, result.ctypes.data, price.ctypes.data)
        q[:,j] = result
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(solve, range(LANES)))
    return q
