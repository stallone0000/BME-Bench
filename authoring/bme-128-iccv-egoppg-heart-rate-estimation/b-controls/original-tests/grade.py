import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from contextlib import ExitStack, contextmanager
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = Path('/workspace')
sys.path[:0] = [str(HERE),str(HERE/'hidden')]
import phantom
from metrics import score, NAMES, POOL, LIMIT


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


@contextmanager
def runner(job, stage):
    proc = subprocess.Popen([sys.executable,'-IB','worker.py',stage],cwd=job,
                            user=65534,group=65534,extra_groups=[],
                            stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                            env={'PATH':'/usr/bin:/bin','OPENBLAS_NUM_THREADS':'1',
                                 'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','HOME':'/tmp'})
    try:
        yield proc
        proc.stdin.close()
        require(proc.wait(timeout=10)==0 and not proc.stdout.read(1),'worker exit or extra output')
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait()


def request(proc, fs, arrays, count):
    proc.stdin.write(bytes([fs]))
    for arr in arrays:
        proc.stdin.write(np.ascontiguousarray(arr).tobytes())
    proc.stdin.flush()
    data = proc.stdout.read(8*count)
    require(len(data)==8*count,'incomplete response')
    result = np.frombuffer(data,dtype='f8')
    require(np.isfinite(result).all(),'non-finite response')
    return result


def main():
    hashes = dict(line.split()[::-1] for line in (HERE/'manifest').read_text().splitlines())
    with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
        job = Path(tmp)
        for name,expected in hashes.items():
            path = ROOT/name
            require(path.is_file() and not path.is_symlink(),f'missing regular file {name}')
            data = path.read_bytes()
            same = hashlib.sha256(data).hexdigest()==expected
            if name=='sensor.py':
                require(same,'fixed acquisition code changed')
            else:
                require(not same,f'unchanged module {name}')
            (job/name).write_bytes(data)
            (job/name).chmod(0o644)
        shutil.copyfile(HERE/'worker.py',job/'worker.py')
        (job/'worker.py').chmod(0o644)
        job.chmod(0o755)
        sys.path.insert(0,str(job))
        import sensor
        optics = stack.enter_context(runner(job,'optical'))
        tracker = stack.enter_context(runner(job,'rate'))
        values = []
        for i in range(len(phantom.SETTINGS)):
            group = []
            for j in range(4):
                video, imu, fs, ref, rate = phantom.record(i,j)
                inputs = sensor.acquire(video,imu)
                increments = request(optics,fs,(*inputs,imu),len(video))
                require(increments[-1]==0,'nonzero terminal pad')
                wave = sensor.integrate(increments,fs)
                sigma = np.std(wave[3*fs:-3*fs])
                require(np.isfinite(sigma) and sigma>0,'invalid pulse variation')
                pred = request(tracker,fs,[wave],27)
                require(np.all((pred>=40)&(pred<=170)),'unsafe rate')
                row = score(wave,pred,ref,rate,imu,fs)
                require(np.isfinite(row).all(),'invalid score')
                group.append(row)
            values.append(np.mean(group,axis=0))
    values = np.array(values)
    pooled = values.mean(0)
    report = dict(names=NAMES, regimes=values.tolist(), pooled=pooled.tolist(),
                  failed_per_regime=(values>LIMIT).sum(1).tolist())
    print(json.dumps(report),flush=True)
    require(np.all(pooled<=POOL) and np.all(values<=LIMIT),'quantitative limits exceeded')
    Path('/logs/verifier/reward.txt').write_text('1.0\n')


if __name__=='__main__':
    main()
