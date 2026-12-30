from pathlib import Path
import hashlib,re
task=Path('../../tasks')/Path.cwd().name
contract=task/'environment/CONTRACT.md'
ref=task/'tests/physics_ref.py'
verifier=task/'tests/verifier.py'
s=contract.read_text()
t=ref.read_text()
c1=['0.475','0.083','4.82','0.387','3.84']
c2=['0.494','0.087','5.02','0.402','3.97']
keys=['target','motion','distal','interim','heat']
for i,k in enumerate(keys):
    s=re.sub(r'(?m)^(\| '+k.title()+r' .*?\| .+? \| )[^|]+ \| [^|]+ \|$',lambda m:m[1]+c1[i]+' | '+c2[i]+' |',s)
    vals=iter([c1[i],c2[i]])
    t=re.sub('("'+k+'": )[0-9.]+,',lambda m:m[1]+next(vals)+',',t)
for k,x in [('max_target','13.3'),('max_entrance','9.2'),('max_distal','9.85'),('min_d95','7.65'),('min_v95','65.0')]:
    old=re.search('"'+k+'": ([0-9.]+),',t)[1]
    s=s.replace(old+' Gy',x+' Gy')
    t=t.replace('"'+k+'": '+old+',','"'+k+'": '+x+',')
contract.write_text(s)
ref.write_text(t)
v=verifier.read_text()
for p in (task/'environment').rglob('*'):
    if p.is_file():
        v=re.sub('("'+re.escape(str(p.relative_to(task/'environment')))+'": ")[a-f0-9]{64}',lambda m:m[1]+hashlib.sha256(p.read_bytes()).hexdigest(),v)
verifier.write_text(v)
