import hashlib
import math
import multiprocessing
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile
import time

TEST = Path(__file__).resolve().parent
sys.path.insert(0, str(TEST))
from generate import generate

SEED = (1723, 859327)
POOL = (.098, .0435, 11.7, 10.)
WORST = (.114, .052, 13.1, 11.0)
WORK = Path('/workspace')
MARK = b'// EXTENSION POINT\n'

def digest(data):
    return hashlib.sha256(data).hexdigest()

def limit():
    for key, cap in ((resource.RLIMIT_AS, 1024<<20), (resource.RLIMIT_FSIZE, 32<<20),
                     (resource.RLIMIT_CORE, 0)):
        resource.setrlimit(key,(cap,cap))
    os.setgroups([])
    os.setgid(65534)
    os.setuid(65534)

def prepare(base):
    build = base/'candidate'
    build.mkdir()
    base.chmod(0o711)
    build.chmod(0o755)
    for line in (TEST/'sources').read_text().splitlines():
        name, checksum, *initial = line.split()
        path = WORK/name
        if path.is_symlink() or not path.is_file() or path.stat().st_size>1048576:
            raise ValueError(name)
        data = path.read_bytes()
        frozen = data
        if initial:
            frozen = data[:data.index(MARK)+len(MARK)]
            if digest(data)==initial[0]:
                raise ValueError('unimplemented '+name)
        if digest(frozen)!=checksum:
            raise ValueError('changed fixed source '+name)
        (base/name).write_bytes(frozen)
        (build/name).write_bytes(data)
    def run(*args, agent=False):
        subprocess.run(args, cwd=build if agent else base, check=True, timeout=150,
                       preexec_fn=limit if agent else None)
    run('gcc','-O3','-c','bwt.c','kalloc.c')
    run('g++','-std=c++17','-O3','-I.','-DAUDIT','driver.cpp','seed.cpp','pe.cpp',
        str(TEST/'audit.cpp'),'bwt.o','kalloc.o','-o','audit')
    # Link the candidate separately. Never execute a submitted build script.
    run('g++','-std=c++17','-O3','-c','driver.cpp')
    for obj in ('bwt.o','kalloc.o','driver.o'):
        (build/obj).write_bytes((base/obj).read_bytes())
    out = build/'bin'
    out.mkdir()
    os.chown(out,65534,65534)
    run('g++','-std=c++17','-O3','-static','seed.cpp','pe.cpp','driver.o',
        'bwt.o','kalloc.o','-o','bin/mapper',agent=True)
    return out

def regime(args):
    path, binary, start = args
    def isolate():
        os.chroot(binary)
        os.chdir('/')
        limit()
    output = path.with_suffix('.out')
    with path.open('rb') as inp,output.open('wb') as out:
        budget=360-(time.monotonic()-start)
        subprocess.run(['/mapper'],stdin=inp,stdout=out,stderr=subprocess.DEVNULL,
                       env={},check=True,timeout=budget,preexec_fn=isolate)
    checksum = digest(output.read_bytes())
    with path.open('rb') as inp:
        result=subprocess.check_output([path.parent/'audit',output],stdin=inp,timeout=30,text=True)
    output.unlink()
    *row,n,loci=map(float,result.split())
    if len(row)!=4 or not all(map(math.isfinite,row)) or n!=960:
        raise ValueError('score')
    return path.name, row, n, loci, checksum

def score(base):
    binary = prepare(base)
    generate(base,SEED)
    results=[]
    trace=hashlib.sha256()
    start=time.monotonic()
    cases=[(path,binary,start) for path in sorted(base.glob('panel[0-9][0-9]'))]
    with multiprocessing.get_context('fork').Pool(2) as pool:
        for name,row,n,loci,checksum in pool.imap(regime,cases):
            trace.update(checksum.encode())
            results.append(row)
            print(name,*[f'{v:.10f}' for v in row], int(n),int(loci),flush=True)
    if len(results)!=12:
        raise ValueError('missing batch')
    pooled=[sum(x)/len(x) for x in zip(*results)]
    worst=list(map(max,zip(*results)))
    print('pooled',*pooled)
    print('maxima',*worst)
    print('output digest',trace.hexdigest())
    return all(v<=c+1e-10 for v,c in zip(pooled+worst,POOL+WORST))

if __name__=='__main__':
    start=time.monotonic()
    try:
        with tempfile.TemporaryDirectory() as d:
            ok=score(Path(d))
    except Exception as err:
        print('Rejected',str(err)[:300])
        ok=False
    print('verifier seconds',round(time.monotonic()-start,3))
    sys.exit(0 if ok else 1)
