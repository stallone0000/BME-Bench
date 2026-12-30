"""Check independent samples from the generator against the public protocol."""
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
blocks=pairs=0
with TemporaryDirectory() as tmp:
 for trial in range(2):
  subprocess.run(['/tmp/generate',tmp,'32','29269237'],check=True)
  data=[(Path(tmp)/f'regime_{r}.{ext}').read_bytes() for r in range(6) for ext in ('in','truth')]
  if trial:assert data==previous
  previous=data
 for r in range(6):
  with (Path(tmp)/f'regime_{r}.in').open() as inp,(Path(tmp)/f'regime_{r}.truth').open() as tru:
   assert int(next(inp))==int(next(tru))==32
   for _ in range(32):
    header=next(inp).split()
    L,H,N=map(int,header[:3])
    assert list(map(int,next(tru).split()))==[L,H,N]
    genotypes=[list(map(int,next(tru).split())) for _ in range(4)]
    f=[]; paths=[]
    for k in range(L*H):
     freq,path=next(inp).split()
     assert .001<=float(freq)<=1 and 200<=len(path)<=900 and set(path)<=set('ACGT')
     f.append(float(freq));paths.append(path)
    assert all(abs(sum(f[l*H:(l+1)*H])-1)<1e-8 for l in range(L))
    table=[];left=N
    while left:
     vals=next(inp).split(); n=int(vals[0])
     assert 1<=n<=min(16,left) and len(vals)==L*H+n+1
     assert 0<=float(vals[1])<=1 and all(.1<=float(x)<=10 for x in vals[2:2+L*H])
     links=list(map(float,vals[2+L*H:]))
     assert all(0<=x<=.5 for x in links)
     table.append((n,links))
     left-=n
    for n,links in table:
     blocks+=1
     obs=[list(map(int,next(tru).split())) for _ in range(n)]
     mixed=len(set(o[0] for o in obs))
     assert mixed<=2
     members=set()
     for i,(col,b,minor,flag) in enumerate(obs):
      pairs+=1
      member,r1,q1,r2,q2=next(inp).split()
      members.add(member)
      assert 50<=len(r1)<=150 and len(r1)==len(q1)==len(q2)==len(r2)
      assert all(5<=ord(c)-33<=41 for c in q1+q2)
      assert col//H==b and minor==(f[col]<.145)
      assert any(genotypes[z][b]==col%H for z in [(0,1),(2,3),(0,2)][int(member)])
      assert flag==(mixed==2 and any(v<=.01 for v in links[max(0,i-1):i+1]))
     assert len(members)==1
   assert not inp.read().strip() and not tru.read().strip()
print(f'Validated 192 trios, {blocks} partitions and {pairs} fragments. Regenerated data match byte for byte.')
