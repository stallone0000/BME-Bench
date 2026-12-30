import io,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'tasks'/Path(__file__).resolve().parents[1].name/'tests'))
import panels
from diffuse import rc
if len(sys.argv)>1: panels.seed=int(sys.argv[1])
for k in range(12):
 out=io.StringIO()
 panels.generate(k,out)
 out.seek(0)
 repeat=both=single=0
 for p in range(40):
    m,n,L,*_=out.readline().split()
    L=int(L)
    dna=[out.readline().split()[1] for i in range(int(m))]
    ends=[min((s[:L],s[-L:]),(rc(s[-L:]),rc(s[:L]))) for s in dna]
    repeat+=len(set(ends))<len(ends)
    for i in range(int(n)):
        r,u,s,v=out.readline().split()
        both+=len(r)!=L and len(s)!=L
        single+=abs(len(r)-L)==abs(len(s)-L)==1
 assert not out.read()
 print(k,repeat,both,single)
