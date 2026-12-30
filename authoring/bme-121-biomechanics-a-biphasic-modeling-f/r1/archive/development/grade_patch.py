from pathlib import Path
a=Path(__file__).resolve().parents[1]
p=a.parents[1]/'tasks'/a.name/'tests/grade.py'
s=(a.parents[1]/'easy-pool'/(a.name+'__round-0')/'tests/grade.py').read_text()
s='import select\nfrom contextlib import contextmanager\n'+s.replace('v.shape!=(8,)','v.shape not in ((8,),(11,))').replace('print(json.dumps(wall.sweep(*json.load(sys.stdin)).tolist(),allow_nan=False))','''for line in sys.stdin:
    geom,m,p=json.loads(line)
    state=wall.sweep(geom,m,[p/3,2*p/3,p])[-1]
    print(json.dumps(state.tolist(),allow_nan=False),flush=True)''')
s=s[:s.index('def run(args')]+'''def monitor():
    global peak
    if time.monotonic()>deadline:
        raise TimeoutError('verification budget')
    usage=0
    for path in Path('/proc').glob('[0-9]*/status'):
        try:
            lines=path.read_text().splitlines()
            if any(l.startswith('Uid:') and l.split()[1]=='65534' for l in lines):
                usage+=sum(int(l.split()[1]) for l in lines if l.startswith('VmRSS:'))
        except OSError:
            continue
    peak=max(peak,usage)
    if usage>=3*1024**2:
        raise MemoryError('aggregate memory')

@contextmanager
def child(args):
    proc=subprocess.Popen(args,cwd=work,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,start_new_session=True,preexec_fn=limit,
        env=dict(PATH='/usr/local/bin:/usr/bin:/bin',HOME='/nonexistent',
                 OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
                 PYTHONHASHSEED='0',PYTHONDONTWRITEBYTECODE='1'))
    try:
        yield proc
        if not proc.stdin.closed:
            proc.stdin.close()
        while proc.poll() is None:
            monitor()
            time.sleep(.025)
        if proc.returncode:
            raise ValueError(f'process exit {proc.returncode}')
    finally:
        try:
            os.killpg(proc.pid,signal.SIGKILL)
        except ProcessLookupError:
            pass
        proc.wait()
        proc.stdout.close()
        proc.stdin.close()

def read(proc,line=False):
    data=bytearray()
    while True:
        monitor()
        if not select.select([proc.stdout],[],[],.025)[0]:
            continue
        block=os.read(proc.stdout.fileno(),4096)
        if not block:
            break
        data.extend(block)
        if len(data)>100000:
            raise ValueError('oversized output')
        if line and b'\\n' in data:
            break
    return data

def run(args,data=None):
    with child(args) as proc:
        if data is not None:
            proc.stdin.write(json.dumps(data).encode())
        proc.stdin.close()
        output=read(proc)
    if data is not None:
        return json.loads(output)

def production(case,m):
    # No submission library enters the trusted state or transport integrator.
    with child(['python3','-sB','-c',validate]) as proc:
        def advance(geom,mat,p):
            proc.stdin.write(json.dumps([geom,mat.tolist(),p]).encode()+b'\\n')
            proc.stdin.flush()
            return json.loads(read(proc,line=True))
        fields=B.cycle(case,m,response=advance)
        proc.stdin.close()
        if read(proc).strip():
            raise ValueError('extra output')
    return fields

'''+s[s.index('def prepare():'):]
s=s.replace('B.fields','B.cycle').replace("    if (m.shape!=(8,)","""    if m.shape==(8,):
        m=np.r_[m,.012,.012,1.2]
    if (m.shape!=(11,) or (m[8:]<[.003,.003,.65]).any()
        or (m[8:]>[.028,.028,1.7]).any()""")
s=s[:s.index('    geom={k:case')]+'''    score=B.errors(production(case,m),target)/np.maximum(base,1e-12)
'''+s[s.index('    if not np.isfinite(score)'):]
s=s.replace('range(12)','range(len(B.design))').replace('len(scores)==12','len(scores)==len(B.design)')
p.write_text(s)
