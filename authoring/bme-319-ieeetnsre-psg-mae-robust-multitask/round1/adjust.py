from pathlib import Path
import re,sys
d=Path(__file__).resolve().parents[3]/'tasks'/Path(__file__).resolve().parents[1].name
v=d/'tests/run_verifier.py'
c=d/'environment/CONTRACT.md'
vs,cs=v.read_text(),c.read_text()
for name,label,line in [('POOLED','Pooled',sys.argv[1:6]),('REGIME','Each regime',sys.argv[6:])]:
 assert len(line)==5
 fields=['neural','chin','flow','shape','contrast']
 body='LIMITS_'+name+' = {\n'+''.join(f'    "{k}": {val},\n' for k,val in zip(fields,line))+'}'
 vs=re.sub('LIMITS_'+name+r' = \{[^}]*\}',body,vs)
 cs=re.sub(r'(?m)^\| '+label+r' \|.*$', '| '+label+' | '+' | '.join(line)+' |',cs)
v.write_text(vs)
c.write_text(cs)
