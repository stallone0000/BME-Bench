#!/bin/sh
set -eu
cd /workspace
./build.sh
python3 - <<'PY'
import subprocess,math
program="""1 1 1 1.2 0.05 0.5
9 9 9 0.25 0.25 0
0
5 9 9 25 100 100 100 0 0 0 0 0 0
9 9 9 12 36 36 36 0 0 0 0 0 0
4 -1 1
5 9 9 7 9 9 9 9 9 11 9 9 13 9 9
"""
for argv,tail,count in [([],"2 2 2 2 .5 .5 1.5 1.5 .2 .2 .035 .035",32),
                        (["fit"],"0.01 "*15+"\n"+"0 "*15,14)]:
    text=subprocess.check_output(["./bench",*argv],input=(program+tail+"\n").encode())
    values=list(map(float,text.split()))
    assert len(values)==count and all(map(math.isfinite,values))
print("Interface OK")
PY
