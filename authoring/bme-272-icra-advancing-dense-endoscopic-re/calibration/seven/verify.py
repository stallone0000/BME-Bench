import os
import sys
import shutil
import subprocess
import tempfile
import hashlib
from pathlib import Path
import numpy as np

sys.path.insert(0, '/tests')
from phantom import patient, REGIMES
from renderer import render

LIMIT = np.array([0.218, 0.268, 0.109, 3.00, 0.0089])
WORST = np.array([0.274, 0.320, 0.134, 3.90, 0.0113])


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def evaluate(raw, truth, K, anchor, query):
    vals = np.frombuffer(raw, '<f8')
    check(np.isfinite(vals).all(), 'nonfinite')
    poses = vals[:112].reshape(7, 4, 4)
    z = vals[112:3184].reshape(48, 64)
    rgb = vals[3184:].reshape(48, 64, 3)
    check(((z >= 18) & (z <= 65)).all() and ((rgb >= 0) & (rgb <= 1)).all(), 'range')
    R = poses[:, :3, :3]
    check(np.abs(poses[0]-np.eye(4)).max() <= 1e-5 and
          np.abs(poses[:, 3]-[0, 0, 0, 1]).max() <= 1e-5 and
          np.abs(poses[:, :3, 3]).max() <= 10 and np.abs(R).max() <= 1.001 and
          np.abs(R@R.transpose(0, 2, 1)-np.eye(3)).max() <= 1e-5 and
          np.abs(np.linalg.det(R)-1).max() <= 1e-5, 'nonrigid pose')
    def centers(p):
        return -np.einsum('nji,nj->ni', p[:, :3, :3], p[:, :3, 3])
    position = np.linalg.norm(centers(poses)-centers(truth), axis=1)[1:]
    def angles(dot):
        return np.degrees(np.arccos(np.clip(dot, -1, 1)))
    angle = angles(((R*truth[:, :3, :3]).sum((1, 2))-1)/2)[1:]
    a, mass = render(z, rgb, K, query)
    b, _ = render(anchor[..., 0], anchor[..., 1:], K, query)
    region = np.s_[6:-6, 6:-6]
    check(mass[region].min() >= .1, 'map hole')
    a, b = a[region], b[region]
    normals = angles((a[..., 1:4]*b[..., 1:4]).sum(2))
    def rms(x):
        return np.sqrt(np.mean(x*x))
    return [position.mean(), angle.mean(), rms(a[..., 0]-b[..., 0]),
            normals.mean(), rms(a[..., 4:]-b[..., 4:])]


def run(path, seed):
    # Only the two solution modules enter the fixed pipeline.
    for name in ('tracking.py', 'mapping.py', 'engine.py', 'renderer.py', 'geometry.py'):
        src = Path('/workspace')/name
        check(src.is_file() and not src.is_symlink(), 'missing module')
        target = path/name
        if name not in ('tracking.py', 'mapping.py'):
            check(src.read_bytes() == (Path('/tests')/name).read_bytes(), 'changed operator')
        else:
            check(hashlib.sha256(src.read_bytes()).hexdigest() not in
                  Path('/tests/starter.sha256').read_text(), 'starter module')
        shutil.copyfile(src, target)
        target.chmod(0o644)
    shutil.copyfile('/tests/worker.py', path/'worker.py')
    (path/"worker.py").chmod(0o644)
    path.chmod(0o755)
    process = subprocess.Popen([sys.executable, '-IB', str(path/'worker.py'), str(path)],
                               stdin=subprocess.PIPE, stdout=subprocess.PIPE, cwd=path,
                               user=65534, group=65534, extra_groups=[])
    scores = []
    try:
        for g in range(len(REGIMES)):
            values = []
            for j in range(7):
                obs, K, prior, truth, anchor, query = patient(seed, g, j)
                process.stdin.write(K.tobytes()+prior.tobytes()+obs.tobytes())
                process.stdin.flush()
                raw = process.stdout.read((112+48*64*4)*8)
                values.append(evaluate(raw, truth, K, anchor, query))
            scores.append(np.mean(values, axis=0))
            print('group', g, *scores[-1], flush=True)
        process.stdin.close()
        check(process.stdout.read(1) == b'' and process.wait() == 0, 'worker exit')
    finally:
        if process.poll() is None:
            process.kill()
            process.wait()
    mean = np.mean(scores, axis=0)
    print('pooled', *mean)
    print('maximum', *np.max(scores, axis=0))
    return (scores <= WORST).all() and (mean <= LIMIT).all()


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as tmp:
        seed = 272450 if sys.argv[1] == 'dev' else int(sys.argv[1])
        sys.exit(0 if run(Path(tmp), seed) else 1)
