import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import stat
import subprocess
import sys
from tempfile import TemporaryDirectory, TemporaryFile
import time

import numpy as np

sys.path.insert(0,'/tests')
from phantoms import CASES,create
from grade import score

POOL=np.array([.71,1.53,.24,.023,1.50])
CAPS=np.array([[.55,1.14,.168,.018,1.11],
               [.80,2.16,.347,.0273,1.88],
               [1.68,2.86,.454,.0365,3.35]])
LABELS=['target','excursion','normal','strain','tail']

def failed(values,caps):
    return [k for k,v,c in zip(LABELS,values,caps) if not (v<=c)]

def execute(cmd,folder,payload=None):
    def limits():
        resource.setrlimit(resource.RLIMIT_AS,(2560<<20,)*2)
        resource.setrlimit(resource.RLIMIT_FSIZE,((128 if payload is None else 1)<<20,)*2)
        resource.setrlimit(resource.RLIMIT_CORE,(0,0))
        if payload is not None:
            os.chroot(folder)
            os.chdir('/')
        os.setgroups([])
        os.setgid(65534)
        os.setuid(65534)
    with TemporaryFile() as out:
        proc=subprocess.Popen(cmd,cwd=folder,stdin=subprocess.PIPE,stdout=out,
            stderr=subprocess.DEVNULL if payload is not None else subprocess.STDOUT,
            env=dict(PATH='/usr/bin:/bin',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'),
            start_new_session=True,preexec_fn=limits)
        try:
            proc.communicate(payload,timeout=150 if payload is None else 30)
        finally:
            try:
                os.killpg(proc.pid,signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
        out.seek(0)
        if proc.returncode:
            if payload is None:
                print(out.read(4000).decode(errors='replace'))
            raise RuntimeError(f'child exit {proc.returncode}')
        return out.read(1<<20)

def build(folder):
    pins={p:h for h,p in (line.split() for line in Path('core.sha256').read_text().splitlines())}
    (folder/'src').mkdir()
    for name in [*pins,'src/ForceModel.cpp','src/ForceDrivenRegistration.cpp','src/Model.h']:
        src=Path('/workspace')/name
        st=src.lstat()
        if not stat.S_ISREG(st.st_mode) or st.st_size>2**20:
            raise ValueError('source format')
        data=src.read_bytes()
        if name in pins and hashlib.sha256(data).hexdigest()!=pins[name]:
            raise ValueError('fixed engine changed')
        (folder/name).write_bytes(data)
        (folder/name).chmod(0o644)
    os.chown(folder,65534,65534)
    execute(['/usr/bin/make','-j1'],folder)

def main():
    start=time.monotonic()
    rows=[]
    with TemporaryDirectory(dir='/tmp') as tmp:
        folder=Path(tmp)
        build(folder)
        for i in range(len(CASES)):
            payload,truth=create(i)
            result=execute(['/register'],folder,payload)
            vals,safety=score(result,truth)
            band=int(np.searchsorted([.50,.80],truth[-1],side='right'))
            bad=failed(vals,CAPS[band])
            if safety[0]<.64 or safety[1]>1.36 or safety[2]<.58 or safety[3]>1.42:
                bad.append('safety')
            rows.append(dict(case=i,band=band,values=vals.tolist(),safety=safety,miss=bad))
            print(json.dumps(rows[-1]),flush=True)
    mean=np.mean([r['values'] for r in rows],axis=0)
    misses=failed(mean,POOL)
    print(json.dumps(dict(pool=mean.tolist(),miss=misses,
        elapsed=time.monotonic()-start,child_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)))
    return not misses and not any(r['miss'] for r in rows)

if __name__=='__main__':
    sys.exit(0 if main() else 1)
