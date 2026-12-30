"""Build and check the public example's output shape only."""
from pathlib import Path
import math
import subprocess
import tempfile
with tempfile.TemporaryDirectory() as tmp:
    exe = tmp + "/smoke"
    subprocess.run(["g++","-std=c++17","-O3","main.cpp","genome.cpp","-o",exe],check=True)
    out = subprocess.check_output([exe],input=Path("smoke.txt").read_bytes()).splitlines()
    sizes = [8,10,8,10,35,4]
    assert len(out)==len(sizes), "expected six rows"
    for row, n in zip(out,sizes):
        p = list(map(float,row.split()))
        assert len(p)==n and all(0<=x<=1 for x in p)
        assert abs(sum(p)-1)<=1e-7
    print("Shape and probability ranges OK")
