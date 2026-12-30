from pathlib import Path
import random, runpy, math
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
v=runpy.run_path(t/'tests/verify.py')
parse=v['parse_and_validate_line']
tokens=('010 101 101 010 1 1 '+'0 1 0 '*12+'0 1 0 '*4).split()
assert parse(' '.join(tokens),3)[1] is None
for j,bad in [(0,'20'),(3,'01'),(4,'2'),(5,'-1'),(6,'nan'),(8,'0.8'),(-1,'inf'),(-1,'-0.1'),(-1,'0.9 0.1')]:
    attempt=tokens.copy()
    attempt[j]=bad
    assert parse(' '.join(attempt),3)[1] is not None
def validate(inp):
    rows=iter(inp.splitlines())
    blocks=0
    for row in rows:
        n,m=map(int,row.split())
        assert 3<=n<=16 and 1<=m<=240
        length=[]
        for i in range(n):
            f,r,a,c,w,l,*samples=next(rows).split()
            assert 0<float(f)<1 and r!=a and set(r+a)<=set('ACGT')
            assert 4<=min(len(r),len(a))<=max(len(r),len(a))<=128
            length.append([len(r),len(a)])
            assert int(c) in (-1,1) and .03<=float(w)<=2 and 0<=float(l)<=.5 and len(samples)==16
            for j in range(0,16,4):
                e,p,u,v=samples[j:j+4]
                assert 0<=float(e)<=8 and 0<=float(p)<=.5 and (i or float(p)==0)
                assert min(int(u),int(v))>=0
        for _ in range(m):
            s,sp,b,err,k,*obs=next(rows).split()
            assert 0<=int(s)<4 and 0<=float(sp)<=1 and int(b) in (0,1) and 0<=float(err)<=.5
            assert 1<=int(k)<=3 and len(obs)==int(k)*6
            sites=list(map(int,obs[::6]))
            assert sites==sorted(set(sites)) and sites[-1]-sites[0]<=2 and 0<=sites[0]<=sites[-1]<n
            for j in range(0,len(obs),6):
                i,alias,sub,gap,anchor,y=obs[j:j+6]
                assert all(0<=float(v)<=1 for v in (alias,sub,gap))
                h=abs(int(anchor))
                assert h==0 or 2<=h<=min(length[int(i)])
                assert y and set(y)<=set('ACGT')
                assert any(abs((h or sz)-len(y))<=1 for sz in length[int(i)])
        blocks+=1
    return blocks
for seed in (v['MAIN_SEED'],int((a/'validation.seed').read_text())):
    rng=random.Random(seed)
    count=0
    for g in v['REGIMES'].values():
        for _ in range(v['BLOCKS_PER_GROUP']):
            count+=validate(v['generate_block'](rng,g)[0])
    b=v['BOUNDARY_SEED'] if seed==v['MAIN_SEED'] else seed+2
    assert validate(v['generate_boundary_suite'](b)[0])==24
    print('validated input bounds',seed,count,'plus 24 boundary blocks')
print('output invalidity checks passed')
