"""Verify hidden release grammar including individual source blocks and snapshot equivalence."""
import hashlib,json,re,sys,tempfile
from pathlib import Path
root=Path(__file__).resolve().parent
t=root.parents[2]/'tasks'/root.parent.name
sys.path.insert(0,str(t/'tests'))
sys.dont_write_bytecode=True
import workloads
aa='[ACDEFGHIKLMNPQRSTVWY]'
def check(steps):
    ref=[]
    hashes=[]
    for idx,(path,head,tail) in enumerate(steps):
        clean=Path(path).read_text().split()
        B,Q,L=map(int,clean[:3])
        assert 1<=B<=512 and 1<=Q<=2400 and L in (4,5)
        raw=head.decode().split()
        if idx==0:
            assert list(map(int,raw[:3]))==[B,len(steps),L]
            assert len(raw)==3+B*5
            roster=[[],raw[3:3+B],raw[3+B:3+2*B]]
            assert set(raw[3:3+B*2])<={'0','1'}
            raw=raw[:3]+raw[3+B*2:]
            ref=[raw[3+b*B:3+(b+1)*B] for b in range(3)]
        else:
            assert raw[0] in ('1','2') and len(raw)==2+B and raw[1] in ('0','1')
            assert all(roster[int(raw[0])][b]==raw[1] or ref[int(raw[0])][b]==raw[b+2] for b in range(B))
            ref[int(raw[0])]=raw[2:]
        for bank in ref:
            for x in bank:
                assert x=='-' or re.fullmatch(aa+'+(?:[*]'+aa+'+)*',x)
        assert all(max(map(len,x.split('*')))>=5 for x in ref[0])
        cols=['*'.join(y for y in row if y!='-') for row in zip(*ref)]
        assert cols==clean[3:B+3] and max(map(len,cols))<=24000 and sum(map(len,cols))<=1500000
        q=tail.decode().split()
        assert int(q[0])==Q and len(q)==1+Q*2 and q[1:]==clean[B+3:]
        for d,x in zip(q[1::2],q[2::2]):
            assert 75<=int(d)<=100 and re.fullmatch(aa+'{5,32}',x)
        hashes.append(hashlib.sha256(head+tail).hexdigest())
    return hashes
with tempfile.TemporaryDirectory(dir=root) as tmp:
    digests={'edge':{k:check(s) for k,s in workloads.edge_streams(tmp)}}
    for n,offset in [('dev',0),('fresh',int((root/'fresh-offset').read_text()))]:
        digests[n]={k:check(s) for k,s in workloads.generate_scored_batches(tmp,t/'tests/canonical/scores',offset)}
        assert len(digests[n])==6
    sets=[set(x for hs in digests[k].values() for x in hs) for k in ['dev','fresh']]
    assert len(sets[0]|sets[1])==60
    print(json.dumps(digests,indent=2))
