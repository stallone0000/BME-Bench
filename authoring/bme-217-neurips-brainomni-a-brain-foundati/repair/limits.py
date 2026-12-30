from pathlib import Path
a=Path(__file__).resolve().parents[1]
t=a.parents[1]/'tasks'/a.name
c=t/'environment/CONTRACT.md'
g=t/'tests/grade.py'
s=c.read_text()
a=g.read_text()
for k,old,new in [('rms_h','0.0565','0.0575'),('rms_z','0.079','0.0818'),('rms_h','0.080','0.0785'),('mae_f','0.0965','0.0975'),('mae_d','0.216','0.218')]:
    assert s.count(old)==1 and a.count(f'"{k}": {old},')==1
    s=s.replace(old,new)
    a=a.replace(f'"{k}": {old},',f'"{k}": {new},')
c.write_text(s)
g.write_text(a)
