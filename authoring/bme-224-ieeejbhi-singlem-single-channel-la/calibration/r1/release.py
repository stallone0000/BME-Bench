from pathlib import Path
import hashlib,re,ast
p=Path('environment/CONTRACT.md')
s=p.read_text()
m=s.index('| All traces')
rows=s[m:].splitlines()
limits=[
[.731,1.425,.117,1.920,.114,.114],
[.726,1.43,.120,1.92,.115,.113],
[.680,1.40,.112,1.90,.109,.109],
[.790,1.47,.124,1.97,.121,.122],
[.700,1.43,.109,1.92,.110,.110],
[.777,1.46,.122,1.98,.121,.119],
[.815,1.48,.122,2.02,.122,.124]]
s=s[:m]
for name,row in zip(rows,limits):
 s+='| '+name.split('|')[1].strip()+' | '+' | '.join(f'{x:.3f}' if x!=.1239 else str(x) for x in row)+' |\n'
p.write_text(s)
b=p.read_bytes()
p=Path('tests/grade.py')
s=p.read_text()
s=re.sub('"CONTRACT.md": .*',f'"CONTRACT.md": ({len(b)}, "{hashlib.sha256(b).hexdigest()}"),',s)
keys=['W','H','L','T','R0','R48']
x=[dict(zip(keys,row)) for row in limits]
for key in keys:
 print(key, x[0][key],(sum(d[key]**2 for d in x[1:])/6)**.5)
 assert x[0][key]<(sum(d[key]**2 for d in x[1:])/6)**.5
s=s[:s.index("POOLED_LIMITS =")] + "POOLED_LIMITS = "+repr(x[0])+"\nREGIME_LIMITS = [\n"+''.join('    '+repr(r)+',\n' for r in x[1:])+']\n'+s[s.index('MAX_SLOTS ='):]
p.write_text(s)
