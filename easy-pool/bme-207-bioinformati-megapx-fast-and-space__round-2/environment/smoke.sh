#!/bin/bash
set -eu
make
printf '2 1 4\n0 1 1 0\nMPEPTIDEK\nVEALK*AGGGL\n- -\n- -\n1\n85 PEPTIDEK\n' | ./screen | python3 -c '
import struct,sys
a=iter(struct.iter_unpack("<I",sys.stdin.buffer.read()))
get=lambda:next(a)[0]
for _ in range(get()):
    n,h,m=get(),get(),get()
    assert 1<=m<=64
    for j in range(2*m):
        for k in range(get()): get()
assert len(list(a))==5
print("binary structure OK")
'
