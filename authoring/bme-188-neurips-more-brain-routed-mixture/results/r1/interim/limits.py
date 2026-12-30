import sys
from pathlib import Path
a = Path(__file__).resolve().parent
t = a.parents[1] / "tasks" / a.name
limits = {
    "W": ("W", 0.0408, 0.0527),
    "X": ("X", 0.224, 0.259),
    "dX": ("Spatial differences of X", 0.390, 0.435),
    "state": ("Adaptation S", 0.077, 0.087),
    "BOLD": ("Clean test BOLD", 0.0745, 0.0915),
    "C": ("C", 0.159, 0.185),
}
p=t/'environment/CONTRACT.md'
s=p.read_text()
s=s[:s.index('| W | 0.')] + ''.join(f'| {name} | {v} | {w} |\n' for name,v,w in limits.values()) + s[s.index('\nSpatial differences concatenate'):]
p.write_text(s)
p=t/'tests/run_verifier.py'
s=p.read_text()
s=s[:s.index('LIMITS_POOLED =')] + ''.join(f'LIMITS_{label} = {{\n'+''.join(f'    "{k}": {v[j]},\n' for k,v in limits.items())+'}\n' for j,label in enumerate(['POOLED','REGIME'],1)) + s[s.index('MEMORY_LIMIT_MIB ='):]
p.write_text(s)
