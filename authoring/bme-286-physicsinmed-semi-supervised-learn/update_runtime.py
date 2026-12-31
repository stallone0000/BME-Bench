from pathlib import Path
task=Path('../../tasks')/Path.cwd().name
e=task/'environment'
p=e/'CONTRACT.md'
s=p.read_text()
for old,new in [('10.804','10.36'),('30.222','28.98'),('13.14','12.6'),('19.856','19.04'),('15.33','14.7'),('1.32.','1.28.'),('1.46 times','1.40 times')]:
 s=s.replace(old,new)
p.write_text(s)
p=task/'tests/grade.py'
s=p.read_text().replace('1.46 * limits','1.40 * limits').replace('site_limit = 1.32','site_limit = 1.28')
s=s.replace('    results = []','''    # Reuse the numerical libraries across cohorts. No labels enter the worker.
    with tempfile.TemporaryDirectory() as tmp, subprocess.Popen(
            [sys.executable, '-IB', here/'worker.py', tmp], cwd=ws,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        try:
            return score(seed, start, proc, Path(tmp), torch, train)
        finally:
            proc.stdin.close()
            proc.wait()


def score(seed, start, proc, path, torch, train):
    results = []''')
start=s.index('            with tempfile.TemporaryDirectory()')
end=s.index('            n = len(inv)',start)
s=s[:start]+'''            np.savez(path/'input.npz',**batch)
            del batch
            proc.stdin.write(b'1')
            proc.stdin.flush()
            if proc.stdout.read(1) != b'1':
                raise RuntimeError("feature extraction failed")
            output = path/'out.npy'
            if output.stat().st_size>1000000:
                raise ValueError("oversize")
            z = np.load(output,allow_pickle=False)
            output.unlink()
'''+s[end:]
p.write_text(s)
(task/'tests/worker.py').write_text('''"""Run the public extractor repeatedly without giving it access to labels."""
import runpy
import sys
from pathlib import Path

root = Path(sys.argv[1])
ws = Path('/workspace')
reply = sys.stdout.buffer
sys.stdout = sys.stderr
sys.path.insert(0,str(ws))
sys.argv = [str(ws/'extract.py'),str(root/'input.npz'),str(root/'out.npy')]
while sys.stdin.buffer.read(1):
    runpy.run_path(sys.argv[0],run_name='__main__')
    reply.write(b'1')
    reply.flush()
''')
