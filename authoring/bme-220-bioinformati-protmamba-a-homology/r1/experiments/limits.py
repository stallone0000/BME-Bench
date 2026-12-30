from pathlib import Path
import re
# Limits in metric order, pooled then maximum over any family.
limits = [
    ('switch', 'Switch', 'Mean of (U − V)² at t in K over all lanes and components, denominator 36 times the size of K', '0.00295','0.00310'),
    ('preview', 'Preview', 'Mean of U² over 36N entries', '0.0675','0.0695'),
    ('full', 'Full', 'Mean of V² over 36N entries', '0.0533','0.0546'),
    ('shared', 'Shared', 'Mean of Z² over 6N entries', '0.0375','0.0385'),
    ('moved', 'Moved', 'Mean of Y² at t in M across all lanes, denominator 12 times the size of M', '0.0350','0.0360'),
    ('handoff', 'Handoff', 'Sum of h[t] G[t] divided by the sum of h[t]', '0.0396','0.0418'),
]
peak='1.56'
p=Path('environment/CONTRACT.md')
s=p.read_text().split('| Error |')[0].replace('PEAK_LIMIT',peak)
s+='''| Error | Family measurement | Suite ceiling | Each family ceiling |
|---|---|---:|---:|
'''
for _,name,definition,avg,cap in limits:
    s+=f'| {name} | {definition} | {avg} | {cap} |\n'
s+="""
The 12 scored families form four regimes of three. For each error, the arithmetic mean of the 12 family measurements must be at most the suite ceiling. In each regime the maximum of the three family measurements must be at most the each-family ceiling. Thus the same family limit applies everywhere, regardless of regime or family size. There is no rounding, weighting by length or compensation across errors.

Reward is 1 exactly when every numerical, storage, coordinate, integration, repeatability, integrity and resource check passes. Any failure yields 0. The public smoke check exercises the interface and byte count only.
"""
p.write_text(s)
p=Path('tests/verify_hidden.py')
s=p.read_text()
s=re.sub('MAX_EXCURSION = [0-9.]+','MAX_EXCURSION = '+peak,s)
for i,name in enumerate(['SUITE','FAMILY']):
    start=s.index(name+'_CEILINGS = {')+len(name+'_CEILINGS = {')
    s=s[:start]+'\n'+''.join(f'    "{row[0]}": {row[3+i]},\n' for row in limits)+s[s.index('}',start):]
p.write_text(s)
