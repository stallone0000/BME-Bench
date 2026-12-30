from pathlib import Path
import re
a = Path(__file__).resolve().parent
t = a.parents[1]/'tasks'/a.name
limits = {
    'Kernel': ('0.0151','0.0182'),
    'Fields': ('0.00223','0.00246'),
    'Sensitivity': ('0.000755','0.000915'),
    'Delivery': ('0.00089','0.00111'),
    'Target': ('0.0159','0.0181'),
    'Burden': ('0.548','0.555'),
}
path = t/'environment/CONTRACT.md'
doc = path.read_text()
for k,(p,m) in limits.items():
    doc,n = re.subn(r'^(\| '+k+r' \| .*? \| )([0-9.]+) \| ([0-9.]+) \|$',lambda match: match[1]+p+' | '+m+' |',doc,flags=re.M)
    assert n==1
path.write_text(doc)
src = (a/'r3/original_score.py').read_text()
data = 'limits = {\n'+''.join(f'    "{k}": ({p}, {m}),\n' for k,(p,m) in limits.items())+'}'
(t/'tests/score.py').write_text(src[:src.index('limits =')] + data + src[src.index('\n\n\ndef tail'):])
