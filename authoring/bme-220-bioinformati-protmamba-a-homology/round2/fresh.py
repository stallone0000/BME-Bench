"""Regenerate the private suite with fresh family RNGs and independent calibrations."""
from pathlib import Path
import random, re, secrets, sys, shutil
d=Path(__file__).resolve().parent
t=d.parents[2]/'tasks'/d.parent.name
tag=sys.argv[1]
out=d/('tests-'+tag)
f=d/(tag+'.seed')
if not f.exists():
    if tag=='validation': assert (d/'frozen.sha256').exists()
    f.write_text(str(secrets.randbits(96))+'\n')
gen=random.Random(int(f.read_text()))
shutil.copytree(t/'tests',out,dirs_exist_ok=True)
p=out/'verify_b.py'
s=p.read_text()
i=s.index('def build_12_hidden_regimes')
j=s.index('    return families',i)
block=s[i:j]
assert len(re.findall(r'PCG64\(\d+\)',block))==12
block=re.sub(r'PCG64\(\d+\)',lambda m: f'PCG64({gen.getrandbits(63)} + offset)',block)
block=re.sub(r'rows, spans, \d+\)\)',lambda m:f'rows, spans, {gen.getrandbits(31)}))',block)
block=block.replace('def build_12_hidden_regimes():','def draw(offset):')
wrapper='''def build_12_hidden_regimes():
    # Reject only on the public input constraints, before calibration or encoding.
    for offset in range(1000):
        cases = draw(offset)
        sizes = [sum(len(row.replace("-", "")) + 1 + (1 + 2*len(sp) if sp else 0)
                     for row,sp in zip(rows,spans)) for _,_,rows,spans,_ in cases]
        density = [sum(b-a for row in case[3] for a,b in row)/n
                   for case,n in zip(cases,sizes)]
        if (min(sizes)>=7000 and max(sizes)<=16384 and min(density)>=.06
                and max(density)<=.15 and .1<=sum(density)/12<=.12):
            print("First legal draw", offset, file=sys.stderr)
            return cases
    raise RuntimeError("no legal input")

'''
p.write_text(s[:i]+wrapper+block+s[j:])
print(out)
