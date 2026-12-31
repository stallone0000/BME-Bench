def exchange(proc, reset, frame):
    # One request outstanding. The response is fixed-size numeric data.
    pickle.dump((reset, frame), proc.stdin, protocol=5)
    proc.stdin.flush()
    status = proc.stdout.read(1)
    if status == b"!":
        raise ValueError(proc.stdout.read(1024).decode(errors="replace").strip())
    if status != b"+":
        raise ValueError("missing or invalid worker response")
    return tuple(np.frombuffer(proc.stdout.read(8*n*m), dtype=np.float64).reshape(n,m)
                 for n,m in ((142,5),(90,3)))


