import sys
import hashlib
import tempfile
from pathlib import Path
import subprocess
import numpy as np
import torch

LIMIT = np.array([0.142, 0.094, 0.06, 0.093, 2.45e-07, 2.45e-07])
WORST = np.array([0.164, 0.105, 0.069, 0.11, 2.5e-07, 2.5e-07])
SEED = 240635779
HASHES = {
    'layers.py':'ae528556affcdc6b5ce2b4fbddec3d1bdfeefe9ae57d8ba32baeaa3cbb029c81',
    'tokenizers.py':'5c41dac5a7f496d19f989177c9d6d4c209d75641afa3ab179c354f087535844e',
    'model.py':'d20a578f9cc657cf04df216961f846383931f921db06521f6655d1c2f42b9fc0'
}


def verify():
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as tmp:
        for name, digest in HASHES.items():
            raw = Path('/workspace', name).read_bytes()
            if name == 'layers.py':
                a = raw.index(b'        # BEGIN COMPILER\n') + len(b'        # BEGIN COMPILER\n')
                b = raw.index(b'        # END COMPILER\n', a)
                stub = b'        raise NotImplementedError\n'
                if raw[a:b].strip() == stub.strip():
                    raise ValueError('plan is still the starter')
                raw = raw[:a] + stub + raw[b:]
            if hashlib.sha256(raw).hexdigest() != digest:
                raise ValueError('protected source differs: ' + name)
            Path(tmp, name).write_bytes(raw)
        sys.path[:0] = [tmp, '/tests']
        from fixtures import generate
        from evaluate import score
        out = Path(tmp, 'cache')
        subprocess.run([sys.executable, '-IB', '/tests/worker.py', str(SEED), str(out)],
                       cwd='/workspace', check=True)
        assert out.stat().st_size == 12*5*210*8
        data = out.read_bytes()
        print('cache digest', hashlib.sha256(data).hexdigest())
        values = []
        with torch.no_grad():
            for k in range(60):
                rec = bytearray(data[k*1680:(k+1)*1680])
                ids = torch.frombuffer(rec, dtype=torch.long, count=30)
                bias = torch.frombuffer(rec, dtype=torch.float64, offset=240).reshape(2,3,30)
                p = generate(SEED, k//5, k%5)
                values.append(score(p, ids, bias))
        grouped = np.array(values).reshape(12,5,6).mean(1)
        pooled = grouped.mean(0)
        np.set_printoptions(linewidth=180, precision=9)
        print('groups', grouped)
        print('mean', pooled)
        print('worst', grouped.max(0))
        print('breaches', (grouped > WORST).astype(int))
        return bool((pooled <= LIMIT).all() and (grouped <= WORST).all())


if __name__ == '__main__':
    sys.exit(0 if verify() else 1)
