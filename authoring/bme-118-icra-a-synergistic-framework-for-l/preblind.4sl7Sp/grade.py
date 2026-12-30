import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = ['/opt/rig', str(HERE)]
from rig import CASES, Firmware, episode

POOL = np.array([.196, .555, .197, .046, .116])
CAP = np.array([.238, .710, .228, .061, .222])
PEAK = 1.80


def evaluate(root):
    manifest = (HERE/"rig.sha256").read_text().splitlines()
    for record in manifest:
        hexdigest, file = record.split()
        if hashlib.sha256((Path("/opt/rig")/file).read_bytes()).hexdigest() != hexdigest:
            raise ValueError("fixed rig changed")
    dest = Path(root)
    dest.chmod(0o755)
    src = Path('/workspace/wbc')
    shutil.copytree('/opt/rig/wbc', dest/'wbc')
    for f in src.glob('*.py'):
        if f.name in ('config.py','runtime.py','__init__.py'):
            continue
        if f.is_symlink() or not f.is_file():
            raise ValueError('invalid source')
        (dest/'wbc'/f.name).write_bytes(f.read_bytes())
    for name in ('cosserat.py','control_node.py'):
        if (dest/'wbc'/name).read_bytes() == (Path('/opt/rig/wbc')/name).read_bytes():
            raise ValueError('unchanged '+name)
    for name in ('cpp','coefficients.bin'):
        (dest/name).symlink_to(Path('/opt/rig')/name)
    shutil.copyfile(HERE/'worker.py',dest/'worker.py')
    fw = Firmware()
    proc = subprocess.Popen([sys.executable,'-IBu','worker.py'],cwd=root,stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE,user=65534,group=65534,extra_groups=(),
                            env=dict(PATH='/usr/bin:/bin',HOME='/tmp',OPENBLAS_NUM_THREADS='1',
                                     OMP_NUM_THREADS='1',MKL_NUM_THREADS='1'))
    def run(frame):
        packet = np.concatenate([np.ravel(x) for x in frame]).astype('<f8')
        proc.stdin.write(packet.tobytes())
        proc.stdin.flush()
        data = np.frombuffer(proc.stdout.read(102*8), '<f8')
        if len(data) != 102:
            raise ValueError('incomplete result')
        return data[:93].reshape(31,3),data[93:]
    rows = []
    ok = True
    try:
        for j,case in enumerate(CASES):
            s,clear,peak,usage = episode(case,fw,run)
            metrics = np.sqrt(s.mean(0))
            passed = bool((metrics <= CAP).all() and clear >= 3.45 and peak <= PEAK)
            print(j+1,*[f'{x:.8f}' for x in (*metrics,clear,peak)],int(passed),*[f"{x:.8f}" for x in usage],flush=True)
            rows.append(s)
            ok &= passed
    finally:
        proc.stdin.close()
        proc.terminate()
        proc.wait()
    pooled = np.sqrt(np.concatenate(rows).mean(0))
    print('pooled',*[f'{x:.8f}' for x in pooled])
    return ok and (pooled <= POOL).all()


if __name__ == '__main__':
    start = time.monotonic()
    with tempfile.TemporaryDirectory() as root:
        success = evaluate(root)
    print('seconds',time.monotonic()-start)
    sys.exit(0 if success else 1)
