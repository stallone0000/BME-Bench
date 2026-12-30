"""Set the common public and private error limits."""
from pathlib import Path
a = Path(__file__).resolve().parent
t = a.parents[1]/'tasks'/a.name
metrics = [
    ('W','W',.0433,.0468),
    ('X','X',.1955,.205),
    ('diff','Spatial differences of X',.371,.382),
    ('S','Slow load S',.0438,.0473),
    ('D','Clean test BOLD',.0625,.0675),
    ('C','C',.139,.1475),
]
p = t/'tests/phantoms_hidden.py'
s = p.read_text()
block = ''
for i,key in enumerate(('POOLED_LIMITS','REGIME_LIMITS'),2):
    block += key+' = {\n'+''.join(f'    "{m[0]}": {m[i]},\n' for m in metrics)+'}\n\n'
p.write_text(s[:s.index('POOLED_LIMITS')] + block + s[s.index('HRF_STD'):])
p = t/'environment/CONTRACT.md'
s = p.read_text()
block = ''.join(f'| {name} | {pool} | {regime} |\n' for _,name,pool,regime in metrics)
p.write_text(s[:s.index('| W |')] + block + s[s.index('\nSpatial differences concatenate'):])
