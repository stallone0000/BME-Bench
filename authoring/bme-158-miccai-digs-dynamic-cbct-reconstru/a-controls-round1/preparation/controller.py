_worker = _pipe = None
_cli_gpu = _cli_rss = 0.


def _close_worker():
    global _worker, _pipe
    if _worker is not None:
        _worker.stdin.close()
        try:
            _worker.wait(timeout=4)
        except subprocess.TimeoutExpired:
            _worker.kill()
            _worker.wait()
        _pipe.close()
        _worker = _pipe = None


def _run_reconstruct_subprocess(scan_path, out_dir, seed, timeout_sec):
    """Run CLI without sharing the ground truth, amortizing CUDA startup across cases."""
    import select
    global _worker, _pipe, _cli_gpu, _cli_rss
    start = time.monotonic()
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    if _worker is None:
        reader, writer = os.pipe()
        _worker = subprocess.Popen(
            [sys.executable, "/tests/cli_worker.py", str(writer)],
            stdin=subprocess.PIPE, text=True, pass_fds=(writer,),
            env={**os.environ, "PYTHONPATH": "/workspace"})
        os.close(writer)
        _pipe = os.fdopen(reader)
    _worker.stdin.write(json.dumps([scan_path, out_dir, seed])+"\n")
    _worker.stdin.flush()
    if not select.select([_pipe], [], [], timeout_sec)[0]:
        _worker.kill()
        _close_worker()
        return -9, time.monotonic()-start, 0., "CLI timeout", 0
    msg = _pipe.readline()
    if not msg:
        _close_worker()
        return -1, time.monotonic()-start, 0., "CLI worker exited early", 0
    rc, err, rss, gpu, calls = json.loads(msg)
    _cli_gpu = max(_cli_gpu, gpu)
    _cli_rss = max(_cli_rss, rss)
    return rc, time.monotonic()-start, rss, err, calls


