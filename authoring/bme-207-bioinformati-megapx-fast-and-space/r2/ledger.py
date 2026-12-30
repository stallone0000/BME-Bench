"""Small exact frames with identical observations and an explicit placement ledger."""
import sys, os, struct, tempfile, subprocess, json
from pathlib import Path
sys.path.insert(0, '/tests')
import grade,workloads
with tempfile.TemporaryDirectory() as tmp:
    os.chmod(tmp,0o755)
    root=Path(tmp)
    scores='/tests/canonical/scores'
    auditor=root/'audit'
    subprocess.run(['g++','-std=c++20','-O2','/tests/auditor.cpp','-o',str(auditor)],check=True)
    # W has only its own key at this loss. Unequal row counts distinguish charges.
    key=sum(18*20**i for i in range(5))
    banks=[['WWWWW']*4,['-']*4,['-']*4]
    steps=[]
    frames=[]
    for e,order in enumerate(['0123','0213','0123','3120','3210']):
        steps.append(workloads.epoch(tmp,'phase'+str(e),banks,4,int(e!=0),[(100,'WWWWW')],5))
        buf=[4]
        for i in map(int,order):
            buf += [1+i,1+i,1,1,i,1,key]
        frames.append((3+8+12 if e==0 else 6,buf,[257]*4+[4]+[1]*4))
    source=root/'emit'
    source.write_text("""#!/usr/bin/python3
import sys,struct
def frame(xs):
    sys.stdout.buffer.write(struct.pack('<%dI'%len(xs),*xs))
    sys.stdout.buffer.flush()
for n,layout,ans in """+repr(frames)+""":
    seen=0
    while seen<n:
        seen+=len(sys.stdin.buffer.readline().split())
    frame(layout)
    sys.stdin.buffer.readline()
    sys.stdin.buffer.readline()
    frame(ans)
""")
    source.chmod(0o755)
    hist,_,_=grade.run_stream(str(source),tmp,steps,tmp,str(auditor),scores)
    a,b,c,d=(64*(1+i)+80 for i in range(4))
    assert [h['retired'] for h in hist]==[[0,0,0],[0,b,c],[0,c,b],[0,0,0],[0,b,c]]
    assert [h['uploaded'] for h in hist]==[[a+d,b,c],[0,c,b],[0,b,c],[0,0,0],[0,c,b]]
    assert [h['pinned'] for h in hist]==[[0,0,0],[0,b,c],[0,b+c,b+c],[0,b+c,b+c],[0,b+c,b+c]]
    assert [h['channel_reads'] for h in hist]==[[5,2,3],[5,3,2],[5,2,3],[5,2,3],[5,3,2]]
    print(json.dumps(hist,indent=2))
