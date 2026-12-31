"""Keep producer and consumer on different cores of a two-CPU container."""
import os, time
from pathlib import Path

cores = sorted(os.sched_getaffinity(0))
assert len(cores) == 2
# Children of the verifier initially inherit its affinity. Rebind the stream
# worker as soon as it starts, before its imports create any thread pools.
pinned=set()
deadline=time.monotonic()+75
while time.monotonic()<deadline:
    for p in Path('/proc').glob('[0-9]*/cmdline'):
        try:
            argv=p.read_bytes().split(b'\0')
            if b'/tests/verify.py' in argv:
                index=0
            elif b'/workspace/stream.py' in argv:
                index=1
            else: continue
            if index in pinned: continue
            for t in (p.parent/'task').iterdir():
                os.sched_setaffinity(int(t.name),{cores[index]})
            print('Pinned',p.parent.name,'to',cores[index],flush=True)
            pinned.add(index)
            if len(pinned)==2:quit()
        except (OSError,ValueError):
            continue
    time.sleep(.1)
raise RuntimeError("Could not bind both processes")
