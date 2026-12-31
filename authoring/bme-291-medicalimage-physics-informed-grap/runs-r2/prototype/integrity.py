from pathlib import Path
A=Path(__file__).resolve().parent
T=A.parents[1]/'tasks'/A.name
p=T/'tests/run_verifier.py'
s=p.read_text().replace("WORKER_CODE = r'''\n","WORKER_CODE = r'''\nimport json\n")
i=s.index('    raw = pickle.dumps',s.index('def send_msg'))
j=s.index('def make_readonly_ns',i)
s=s[:i]+'''    # Only plain metadata and fixed-width numeric data leave the worker.
    meta = {}
    arrays = []
    for key,val in obj.items():
        if isinstance(val, np.ndarray):
            if val.dtype != np.float64:
                raise TypeError(f"{key} must have float64 dtype")
            meta[key] = list(val.shape)
            arrays.append(val.tobytes(order="C"))
        else:
            meta[key] = val
    header = json.dumps(meta).encode()
    raw = struct.pack("!Q",len(header)) + header + b"".join(arrays)
    out_f.write(struct.pack("!Q",len(raw)))
    out_f.write(raw)

'''+s[j:]
i=s.index('    chunks = []',s.index('def _recv_ipc'))
j=s.index('    return pickle.loads',i)
s=s[:i]+'''    if n > 4*1024*1024:
        raise ValueError("oversize worker response")
'''+s[i:j]+'''    raw = b"".join(chunks)
    size, = struct.unpack_from("!Q",raw)
    meta = json.loads(raw[8:8+size])
    offset = 8+size
    for name,shape in meta.items():
        if isinstance(shape,list):
            if name not in ("u", "C", "M", "T", "u_dir", "u_est", "C_e", "M_e", "T_e"):
                raise ValueError("unexpected array")
            count = int(np.prod(shape))
            meta[name] = np.frombuffer(raw,np.float64,count,offset).reshape(shape)
            offset += 8*count
    if offset != len(raw):
        raise ValueError("worker response size mismatch")
    return meta
''' + s[s.index('\n',j):]
s=s.replace('        os.setgid(nobody.pw_gid)','        os.setgroups([])\n        os.setgid(nobody.pw_gid)')
s=s.replace('    peak = np.maximum.reduceat(true_axial[np.argsort(sec)],np.arange(0,N,84))\n    pred = np.maximum.reduceat(uz[np.argsort(sec)],np.arange(0,N,84))','''    peak = np.full_like(payload["radius"], -np.inf)
    pred = peak.copy()
    np.maximum.at(peak, sec, true_axial)
    np.maximum.at(pred, sec, uz)''')
s=s.replace('    metrics_summary = {}','    metrics_summary = {}')
s=s.replace('        "metrics": metrics_summary,','        "metrics": metrics_summary,\n        "seed": SEED,')
s=s.replace('    # Exact analytical','    # Analytical')
p.write_text(s)
