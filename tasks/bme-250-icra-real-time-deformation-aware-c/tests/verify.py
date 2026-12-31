import resource
import sys, struct, subprocess, tempfile, time, hashlib
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from phantom import Phantom, REGIMES, DT

SEED = (870137, 109452713)
N = 64
# Larger tail samples for the fastest bulk excursions and most distal losses.
EXTRA = {9,11}
LIMIT = np.array([4.15, 4.15, 10.85, 7.85, 1.65])
WORST = np.array([5.78, 4.90, 12.65, 11.12, 1.73])
DIGEST = {'geometry.py': 'e2ab3a291c2d93cae5a0e6e8fc13b0cb88427186251be79276a5aef61a7a8728', 'oct_point_cloud.py': 'd71a7a501ee29efefab52f20fd9b1bb4f4ee9ad9a9d0b46cebe70d5508586225', 'pipeline.py': '4fbea51db57beab2b2e934ecb719e4f66a2b2fb157305db51980686228087f2d', 'ros_depth_control.py': '6d822cc084c020e95f909bea5ff3d46967068c76310cb5cefc80cca44014fb0b'}


def run_case(proc, env):
    errors = []
    unsafe = False
    for tick in range(32):
        vol = env.scan()
        proc.stdin.write(struct.pack('<i4d', tick, env.travel, env.pending, env.p, env.vmax))
        proc.stdin.write(vol.tobytes())
        proc.stdin.flush()
        x,z,i,r,v = struct.unpack('<5d',proc.stdout.read(40))
        if not (0 <= x <= 1272 and 0 <= z <= 1338 and 0 <= i < r <= 1338 and 0 <= v <= env.vmax):
            raise ValueError("Invalid estimate or speed")
        ilm,rpe = env.anatomy(0.,0.)
        errors.append((np.hypot(env.x-x,env.z-z), (abs(ilm-i)+abs(rpe-r))/2))
        if env.advance(v) < 65:
            unsafe = True
        if v == 0 or tick == 31 or unsafe:
            unsafe |= v != 0 or not env.penetrated
            hold = []
            for _ in range(3):
                if env.advance(0.) < 65:
                    unsafe = True
                hold.append(env.z-env.target())
            unsafe |= max(map(abs,hold)) > 65
            cost = (tick+1)*DT*env.vmax/(2**.5*env.initial)
            return [*np.mean(errors,axis=0),np.mean(np.abs(hold)),
                    np.mean(np.maximum(hold,0.)**2),cost],int(unsafe)


def metrics(rows):
    m = np.mean(rows,axis=0)
    m[3] = np.sqrt(m[3])
    return m


def evaluate(proc):
    all_rows = []
    failed = unsafe = 0
    for group in range(len(REGIMES)):
        rows = []
        violations = 0
        half = 72 if group in EXTRA else N//2
        for case in range(2*half):
            row, flag = run_case(proc, Phantom(SEED[case//half],group,case%half))
            rows.append(row)
            violations += flag
        all_rows.append(np.mean(rows,axis=0))
        m = metrics(rows)
        print(group, *np.round(m,5), violations, flush=True)
        unsafe += violations
        failed += int(np.any(m > WORST) or violations > 0)
    m = metrics(all_rows)
    print('pool', *np.round(m,5), unsafe, 'failed', failed, flush=True)
    return not failed and (m<=LIMIT).all()


def main():
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        for name, digest in DIGEST.items():
            path = Path('/workspace') / name
            if not path.is_file() or path.is_symlink():
                raise ValueError('Missing source')
            data = path.read_bytes()
            unchanged = hashlib.sha256(data).hexdigest() == digest
            if unchanged == (name in ('oct_point_cloud.py','ros_depth_control.py')):
                raise ValueError('Check editable modules: '+name)
            (folder/name).write_bytes(data)
        (folder/'worker.py').write_bytes((ROOT/'worker.py').read_bytes())
        for f in folder.iterdir():
            f.chmod(0o444)
        folder.chmod(0o755)
        proc = subprocess.Popen([sys.executable,'-I','-B',str(folder/'worker.py')],
                                stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                                cwd=folder,user=65534,group=65534,extra_groups=[])
        try:
            passed = evaluate(proc)
        finally:
            proc.kill()
            proc.wait()
        peak = sum(resource.getrusage(who).ru_maxrss
                   for who in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN))
        print('combined peak KiB', peak)
        return passed and peak <= 3*1024**2

if __name__ == '__main__':
    start = time.monotonic()
    ok = main()
    print('elapsed',round(time.monotonic()-start,3))
    sys.exit(0 if ok else 1)
