from pathlib import Path
p=Path(__file__).resolve()
t=p.parents[2]/'tasks'/p.parent.name
cap = [[.284,.00553,.000706,.180,i,b] for i,b in [
(.023,.00334),(.031,.00577),(.028,.00455),(.025,.00412),
(.031,.00742),(.028,.00380),(.0318,.00726),(.028,.00526),
(.029,.00581),(.0345,.00760),(.027,.00471),(.035,.00572)]]
cap.append([.112,.00354,.000462,.0945,.0254,.00539])
g=t/'tests/grade.py'
g.write_text(''.join('LIMITS = np.array('+repr(cap)+')\n' if x.startswith('LIMITS = ') else x for x in g.read_text().splitlines(True)))
c=t/'environment/CONTRACT.md'
c.write_text(c.read_text().split('### Acceptance limits')[0].rstrip()+'''

### Acceptance limits

Regime numbers identify test groups only and are never supplied as input.

| Group | D | U | S | V | I | B |
|---|---|---|---|---|---|---|
'''+''.join('| '+(str(i+1) if i<12 else 'Pooled')+' | '+' | '.join(map(str,row))+' |\n' for i,row in enumerate(cap)))
