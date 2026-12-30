#!/bin/bash
set -eu
id=bme-136-ieeeacmtcbb-gpupairhmm-high-speed
src=$PWD/tasks/$id/tests/reference.cpp
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
cd "$tmp"
g++ -std=c++17 -O3 "$src" -o ref
echo '1 1
A I I I I
AA' >in
python3 - <<'PY'
from pathlib import Path
import subprocess,struct
for name,c,size in [('negative',-1,0),('end',2,0),('truncated',1,12335),('trailing',1,12337),('NaN',1,12336)]:
 Path('out').write_bytes(struct.pack('<i',c)+b'\xff'*size)
 p=subprocess.run(['./ref'],capture_output=True)
 assert (p.returncode!=0) if name!='NaN' else (p.returncode==0 and all(int(x)>0 for x in p.stdout.split()[1:]))
 print(name,'rejected')
PY
