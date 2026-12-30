from pathlib import Path
import sys,hashlib,tempfile
sys.dont_write_bytecode=True
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
sys.path.insert(0,str(t/'tests'))
import gen_workloads as gen
import verify
c=(t/'environment/CONTRACT.md').read_text()
for pat,_ in verify.FORBIDDEN_PATTERNS:assert pat in c
with tempfile.TemporaryDirectory() as tmp:
    assert verify.check_source_integrity(t/'environment',Path(tmp))[0]
    for seed in [705832,583761944,420096137]:
        gen.BASE_SEED=seed
        gen.generate_all(Path(tmp))
        for f in sorted(Path(tmp).glob('*.in')):
            inp=iter(f.read_text().splitlines())
            streams=epochs=n_ans=0
            for head in inp:
                r,e,k=map(int,head.split())
                assert 1<=r<=8 and 1<=e<=12 and 1<=k<=96
                streams+=1
                for i in range(r):
                    read,*qs=next(inp).split()
                    assert 1<=len(read)<=256 and set(read)<=set('ACGTN')
                    assert len(qs)==4
                    for q,lo,hi in zip(qs,[4,5,5,1],[42,44,44,16]):
                        assert len(q)==len(read) and all(lo<=ord(ch)-33<=hi for ch in q)
                for ep in range(e):
                    epochs+=1
                    h=int(next(inp))
                    n_ans+=r*h
                    assert 1<=h<=160
                    for j in range(h):
                        hap=next(inp)
                        assert 2<=len(hap)<=512 and set(hap)<=set('ACGTN')
            if f.name=='suite12.in':assert streams==24 and epochs==240
            print(seed,f.name,streams,epochs,n_ans,hashlib.sha256(f.read_bytes()).hexdigest())
print('valid inputs, public marker hashes and audit patterns')
