from pathlib import Path
p=Path('tests/receiver_worker.py')
s=p.read_text().replace('import traceback','import traceback\nimport contextlib')
s=s.replace('    for tup in (indices, side, sigma):','    for tup in ((received,), indices, side, sigma):').replace('    snaps = [hashlib.sha256(received.tobytes()).hexdigest()]','    snaps = []').replace('snaps.append(hashlib.sha256(arr.tobytes()).hexdigest())','snaps.append((arr.dtype.str, arr.shape, arr.strides, hashlib.sha256(arr.tobytes()).hexdigest()))')
s=s.replace('                data = np.load(in_path)','''                if cmd["reset"]:
                    device = Instrument(800)
                    if type(device.patch_embed) is not backbone.MultiScalePatchEmbedding or _state_digests(device) != before_state:
                        raise RuntimeError("invalid instrument on stream reset")
                data = np.load(in_path, allow_pickle=False)''')
s=s.replace('                y = device.patch_embed.recover(received, indices, side, sigma)','''                with contextlib.redirect_stdout(sys.stderr):
                    y = device.patch_embed.recover(received, indices, side, sigma)''')
s=s.replace('if is_ndarray:\n                    np.save(out_path, y)','if dtype_ok and shape_ok:\n                    np.save(out_path, y, allow_pickle=False)')
p.write_text(s)
p=Path('tests/hidden_grader.py')
s=p.read_text()
s=s[:s.index('# Exact CONTRACT')] + '''AXES = ("voltage","slope","rhythm","local_peak","representation")
# Limits are specified in millionths.
LIMITS = [
    (119, 52.5, 44.5, 354, 35.2),
    (120, 53.5, 45.5, 340, 34.0),
    (125, 55, 46, 372, 40),
    (117, 52, 45, 338, 37),
]
POOL = (119, 52.5, 44.5, 347, 36)
MAX_MAGNITUDE = 12.0
MAX_RSS_MIB = 3072.0


''' + s[s.index('def _sha256_bytes'):]
s=s.replace('    return (len(errs) == 0), errs','''    residual = np.max(np.abs(np.mean(Y.astype(np.float64)**2,axis=-1)-1))
    if residual > 2e-7:
        errs.append(f"energy deviation {residual:.7g}")
    return (len(errs) == 0), errs''')
s=s.replace('stderr=subprocess.PIPE','stderr=subprocess.DEVNULL').replace('self._read_line(30.0)','self._read_line(self._remaining())').replace('self._read_line(15.0)','self._read_line(self._remaining())')
s=s.replace('def call(self, tag: str, received','def call(self, tag: str, reset, received').replace('{"cmd": "call", "in_path":','{"cmd": "call", "reset": reset, "in_path":')
s=s[:s.index('def main()')] + '''def score(rows, ceilings):
    means = {k:float(np.mean([row[k] for row in rows])) for k in AXES}
    limits = {k:v/1e6 for k,v in zip(AXES,ceilings)}
    return dict(values=means, ceilings=limits,
                headroom_pct={k:100*(1-means[k]/limits[k]) for k in AXES},
                failed_axes=[k for k in AXES if not means[k] <= limits[k]])


def verify(root, report):
    ok, errors = _check_frozen_files()
    if not ok:
        raise ValueError(errors)
    ref = _load_untouched_reference_instrument(root)
    client = ReceiverClient(root, 600)
    cases = report["cases"]

    def call(epoch, reset):
        msg, y = client.call("current", reset, *(epoch[k] for k in ("received","indices","side","sigma")))
        if not msg.get("ok"):
            raise RuntimeError(msg.get("error","worker failed"))
        if y is None or not msg["dtype_ok"] or not msg["shape_ok"]:
            raise ValueError("expected float32 [1,19,800]")
        if msg["mutated"] or not msg["state_intact"]:
            raise ValueError("modified input or model state")
        if not np.isfinite(y).all():
            raise ValueError("nonfinite waveform")
        return y

    try:
        if not client.init_resp.get("class_ok"):
            raise RuntimeError(client.init_resp)
        # Check a two-epoch prefix twice on separate instruments.
        prefix = []
        for repeat in range(2):
            gen = stream(ref, 0, seed=201715)
            for i in range(2):
                epoch = next(gen)
                estimate = call(epoch,i==0)
                valid, issues = _check_recording_integrity(estimate,epoch["received"])
                if not valid:
                    report["errors"].append(["check",i,issues])
                if repeat == 0:
                    prefix.append(estimate)
                elif not np.array_equal(prefix[i],estimate):
                    report["errors"].append(["nonrepeatable",i])
        means = []
        for profile, (_, widths, _, _) in enumerate(PROFILES):
            hashes, rows, errors = [], [], []
            peak_energy_error = 0.
            start = time.monotonic()
            for i, epoch in enumerate(stream(ref,profile)):
                # The generator stays suspended until the returned samples
                # have been copied, checked and scored by this process.
                x = epoch["X"]
                y = call(epoch,i==0)
                hashes.append(_sha256_bytes(y.tobytes()))
                valid, issues = _check_recording_integrity(y,epoch["received"])
                peak_energy_error = max(peak_energy_error,float(np.max(abs(np.mean(y.astype("d")**2,axis=-1)-1))))
                if not valid:
                    errors.append([i,issues])
                with torch.no_grad():
                    rows.append(_compute_metrics(ref,x,y,epoch["received"],*ref(torch.from_numpy(x))))
            if len(rows) != EPOCHS:
                raise RuntimeError("incomplete stream")
            details = score(rows,LIMITS[profile])
            means.append(details["values"])
            cases.append(dict(id=list(widths),passed=not errors and not details["failed_axes"],
                              errors=errors,elapsed=time.monotonic()-start,sha256=hashes,
                              peak_energy_error=peak_energy_error,epochs=rows,**details))
        report["pooled"] = score(means,POOL)
        end = client.close()
        if not end.get("state_intact"):
            raise RuntimeError(end)
        report["peak_rss_mib"] = end["maxrss_kb"]/1024
        if report["peak_rss_mib"] > MAX_RSS_MIB:
            report["errors"].append("memory limit")
    finally:
        client.kill()


if __name__ == "__main__":
    start = time.monotonic()
    torch.set_num_threads(1)
    LOG_DIR.mkdir(parents=True,exist_ok=True)
    report = dict(errors=[],cases=[],reward=0.0)
    try:
        with tempfile.TemporaryDirectory() as d:
            verify(Path(d),report)
        if not report["errors"] and all(c["passed"] for c in report["cases"]) and not report["pooled"]["failed_axes"]:
            report["reward"] = 1.0
    except Exception as exc:
        import traceback
        traceback.print_exc()
        report["errors"].append(repr(exc))
    report["wall_time_sec"] = time.monotonic()-start
    (LOG_DIR/"results.json").write_text(json.dumps(report,indent=2)+"\\n")
    (LOG_DIR/"reward.txt").write_text(str(report["reward"])+"\\n")
'''
p.write_text(s)
