def run_stream(binary, cwd, steps, out_dir, auditor, scores):
    """Send one release at a time and close the input only after the final result."""
    import struct
    import threading
    start = time.monotonic()
    history, fingerprints = [], []
    prior, debt = {}, 0
    written = 0
    with subprocess.Popen([binary], cwd=cwd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL, preexec_fn=make_preexec(),
                          env={"PATH":"/usr/bin:/bin","LC_ALL":"C"}) as proc:
        timer = threading.Timer(PROC_TIMEOUT_SEC, proc.kill)
        timer.start()
        try:
            for e, (path, header, tail) in enumerate(steps):
                with open(path) as f:
                    B,Q,_ = map(int, f.readline().split())
                proc.stdin.write(header)
                proc.stdin.flush()
                buf = bytearray()

                def take(n):
                    nonlocal written
                    written += n
                    if written > OUT_LIMIT_BYTES:
                        raise ValueError("stream output limit")
                    chunk = proc.stdout.read(n)
                    if len(chunk)!=n:
                        raise ValueError("truncated output or timeout")
                    buf.extend(chunk)
                    return chunk

                def count(upper):
                    x, = struct.unpack("<I",take(4))
                    if not 1 <= x <= upper:
                        raise ValueError(f"invalid field {x} outside 1..{upper}")
                    return x

                active = {}
                for p in range(count(128)):
                    off = len(buf)
                    bits = count(2000000)*64
                    count(5)
                    for j in range(count(64)):
                        t = count(B)
                        take(4*t)
                        bits += 64+16*t
                        take(4*count(3200000))
                    active[bytes(buf[off:])] = bits
                proc.stdin.write(tail)
                proc.stdin.flush()
                take(4*(B*Q+B+Q))
                out = os.path.join(out_dir,"frame.bin")
                with open(out,"wb") as f:
                    f.write(buf)
                aud = run_auditor(auditor,scores,path,out)
                os.unlink(out)
                if not aud.get("ok"):
                    raise ValueError(aud.get("error","audit failed"))
                if sum(active.values()) != aud["storage_bits"]:
                    raise ValueError("panel accounting mismatch")
                retired = sum(bits for panel,bits in prior.items() if panel not in active)
                aud["retired"] = retired
                aud["quarantine"] = retired + debt
                prior, debt = active, retired
                fingerprints.append(hashlib.sha256(buf).hexdigest())
                history.append(aud)
            proc.stdin.close()
            if proc.stdout.read(1) or proc.wait()!=0:
                raise ValueError("trailing bytes, timeout or nonzero exit")
        finally:
            timer.cancel()
            if proc.poll() is None:
                proc.kill()
            proc.wait()
    return history, fingerprints, round(time.monotonic()-start,3)

def trace_cost(history):
    n = len(history)
    def avg(key,den):
        return sum(Fraction(x[key],x[den]) for x in history)/n
    return {
        "storage":avg("storage_bits","E"),
        "build_writes":avg("sum_hm","E"),
        "read_traffic":64*avg("sum_h","B"),
        "false_dispatches":sum(Fraction(x["F"],x["W"]*x["B"]) for x in history)/n,
        "quarantine_peak":max(Fraction(x["quarantine"],x["E"]) for x in history)
    }

