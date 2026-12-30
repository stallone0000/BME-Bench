

def quantize(stream, weights):
    import ctypes
    from pathlib import Path
    native = ctypes.CDLL(str(Path(__file__).with_name('kernel.so')))
    fn = native.quantize
    fn.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    fn.restype = None
    q = np.empty(stream.shape[:2], np.int8)
    for j in range(LANES):
        lane = np.ascontiguousarray(stream[:, j])
        result = np.empty(len(lane), np.int8)
        fn(len(lane), lane.ctypes.data, weights.ctypes.data, result.ctypes.data)
        q[:,j] = result
    return q
