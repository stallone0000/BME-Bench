import ast
import sys
import os
import json
import time
import pathlib
import tempfile
import subprocess
import numpy as np
import torch

Path = pathlib.Path
root = Path('/opt/array')
sys.path[:0] = [str(root), str(Path(__file__).resolve().parent)]
from codec import RVQ
from device import field
from losses import get_time_loss, get_frequency_domain_loss
from phantom import epoch, PROFILES

SEED = 194610337
REPEATS = 6
POOL = np.array([.0685, .0685, .172, .103, .219])
LIMIT = np.array([.088, .1005, .182, .110, .239])

def score(p, j, path):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 200000:
        raise ValueError('output size')
    with np.load(path, allow_pickle=False) as data:
        z, w = data['z'], data['words']
    assert z.dtype == np.float64 and z.shape == j.shape
    assert np.isfinite(z).all() and abs(z).max() <= 10
    assert w.dtype == np.int64 and w.shape == (16,64,4)
    assert w.min() >= -1 and w.max() < 256
    assert (w[:,:,:2] >= 0).all()
    assert not ((w[:,:,2] < 0) & (w[:,:,3] >= 0)).any()
    assert (w[:,:,2:] >= 0).sum() <= p['budget']
    L = field(p['query'],p['gain'])
    q = RVQ().decode(torch.from_numpy(w)).double().numpy()
    y, pred = [torch.from_numpy(L @ a)[None,:,None,:] for a in (j,q)]
    blind = ~p['valid'].any(1)
    def rms(x):
        return np.mean(x*x)**.5
    return [rms(z-j), rms((L @ (z-j))[blind]), get_time_loss(pred,y).item(),
            get_frequency_domain_loss(pred,y)[0].item(),
            get_time_loss(pred.diff(dim=-1), y.diff(dim=-1)).item()]


def verify():
    start = time.monotonic()
    torch.manual_seed(0)
    with tempfile.TemporaryDirectory() as name:
        work = Path(name)
        for src in root.glob('*.py'):
            ref = src.read_text()
            if src.stem in ('spatial','codec'):
                candidate = (Path('/workspace')/src.name).read_text()
                prefix, region = ref.split('    # BEGIN EDIT\n')
                suffix = region.split('    # END EDIT\n')[1]
                assert candidate.startswith(prefix+'    # BEGIN EDIT\n')
                assert candidate.endswith('    # END EDIT\n'+suffix)
                assert candidate != ref, 'unmodified ' + src.name
                # Bind the submitted method inside the existing class only.
                import textwrap
                body = candidate[len(prefix+'    # BEGIN EDIT\n'):-len('    # END EDIT\n'+suffix)]
                module = ast.parse(textwrap.dedent(body))
                method = 'recover' if src.stem == 'spatial' else 'pack'
                assert len(module.body) == 1 and isinstance(module.body[0], ast.FunctionDef)
                assert module.body[0].name == method and not module.body[0].decorator_list
                ref = prefix + textwrap.indent(textwrap.dedent(body), '    ') + '\n' + suffix
            (work/src.name).write_text(ref)
        work.chmod(0o755)
        out = work/'data'
        out.mkdir()
        os.chown(out,65534,65534)
        proc = subprocess.Popen(['python3','-B','run.py'],cwd=work,stdin=-1,stdout=-1,
                                text=True,user=65534,group=65534,extra_groups=[],env={
                                    'PATH':os.environ['PATH'], 'HOME':str(out),
                                    'OMP_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2',
                                    'MKL_NUM_THREADS':'2','TORCH_NUM_THREADS':'2'})
        rows = []
        try:
            for i, profile in enumerate(PROFILES):
                values = []
                for k in range(REPEATS):
                    p,j = epoch(np.random.default_rng([SEED,i,k]), profile)
                    np.savez(work/'input.npz', **p)
                    proc.stdin.write('input.npz data/out.npz\n')
                    proc.stdin.flush()
                    assert proc.stdout.readline().strip() == 'done', 'worker failed'
                    values.append(score(p,j,out/'out.npz'))
                    (out/'out.npz').unlink()
                rows.append(np.mean(values,axis=0))
                print(i, rows[-1], flush=True)
        finally:
            proc.stdin.close()
            if proc.poll() is None and sys.exc_info()[0] is not None:
                proc.kill()
            if proc.wait(timeout=10):
                raise RuntimeError('worker exited abnormally')
    rows = np.array(rows)
    assert np.isfinite(rows).all()
    avg = rows.mean(0)
    ok = bool((avg <= POOL).all() and (rows <= LIMIT).all())
    print(json.dumps(dict(rows=rows.tolist(), pooled=avg.tolist(), passed=ok,
                          elapsed=time.monotonic()-start)))
    return ok


if __name__ == '__main__':
    sys.exit(0 if verify() else 1)
