"""Reproduce the independent draw without touching the shipped fixtures."""
import hashlib
import subprocess
from pathlib import Path
seed=int(hashlib.sha256(b'followup-unseen-v8').hexdigest()[:8],16)
if __name__=='__main__':
    for i in [1,2]:
        subprocess.run([Path(__file__).parent/'verify.sh','oracle',f'fresh{i}',str(seed)],check=True)
