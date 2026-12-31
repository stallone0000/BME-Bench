"""Run the public extractor repeatedly without giving it access to labels."""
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
