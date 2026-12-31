from pathlib import Path
import re,sys
doc=Path("environment/CONTRACT.md")
scoring=Path("tests/scoring.py")
s=scoring.read_text()
d=doc.read_text()
names = ['source','volume','structure','active','quiet']
def assign(tier,values):
    return tier+' = {\n'+''.join(f'    "{key}": {v},\n' for key,v in zip(names,values))+'}'
pooled,reg=sys.argv[1:6],sys.argv[6:]
assert len(reg)==5
for tier,vals in [('POOLED_LIMITS',pooled),('REGIME_LIMITS',reg)]:
    s=re.sub(tier+r' = \{[^}]*\}',assign(tier,vals),s)
for key,a,b in zip(names,pooled,reg):
    d=re.sub(r'(^\| '+key.capitalize()+r' \| [^|]+\|).*$',rf'\g<1> {a} | {b} |',d,flags=re.M)
doc.write_text(d)
scoring.write_text(s)
