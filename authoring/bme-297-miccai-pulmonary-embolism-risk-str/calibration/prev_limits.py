from pathlib import Path
p=Path(__file__).resolve()
t=p.parents[2]/'tasks'/p.parent.name
cap = [
[.28,.0057,.00071,.193,.020,.00332],
[.28,.0057,.00071,.193,.030,.00575],
[.28,.0057,.00071,.193,.024,.00448],
[.28,.0057,.00071,.193,.024,.00412],
[.28,.0057,.00071,.193,.031,.00734],
[.28,.0057,.00071,.193,.023,.00378],
[.28,.0057,.00071,.193,.029,.00722],
[.28,.0057,.00071,.193,.023,.00525],
[.28,.0057,.00071,.193,.026,.00566],
[.28,.0057,.00071,.193,.032,.00753],
[.28,.0057,.00071,.193,.024,.00466],
[.28,.0057,.00071,.193,.035,.00556],
[.113,.00362,.000455,.0975,.0258,.00536]]
g=t/'tests/grade.py'
g.write_text(''.join('LIMITS = np.array('+repr(cap)+')\n' if x.startswith('LIMITS = ') else x for x in g.read_text().splitlines(True)))
c=t/'environment/CONTRACT.md'
c.write_text(c.read_text().split('### Acceptance limits')[0].rstrip()+'''

### Acceptance limits

Regime numbers identify test groups only and are never supplied as input.

| Group | D | U | S | V | I | B |
|---|---|---|---|---|---|---|
'''+''.join('| '+(str(i+1) if i<12 else 'Pooled')+' | '+' | '.join(map(str,row))+' |\n' for i,row in enumerate(cap)))
