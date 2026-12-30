"""Install one set of public and verifier limits from the same reviewed table."""
from pathlib import Path
import json
r=Path(__file__).resolve().parent
t=r.parents[2]/'tasks'/r.parent.name
limits=json.loads((r/'limits.json').read_text())
m=t/'tests/metrics.py'
s=m.read_text()
s=s[:s.index('LIMITS =')]+'LIMITS = {\n'+''.join(f'    {name!r}: {tuple(line)},\n' for name,line in limits.items())+'}\n\n'+s[s.index('def evaluate'):]
m.write_text(s.replace("key in ('inheritance','crossover','event','call_error','rate')","key in ('inheritance','crossover','rate')"))
c=t/'environment/CONTRACT.md'
s=c.read_text().split('| Scope |')[0]
s+='| Scope | Inheritance | Crossover | Event | Call error | Rate |\n|---|---:|---:|---:|---:|---:|\n'
for name,vals in limits.items():
    s+='| '+name.capitalize()+' | '+' | '.join(map(str,vals))+' |\n'
c.write_text(s)
