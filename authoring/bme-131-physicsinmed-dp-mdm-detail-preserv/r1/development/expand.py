from pathlib import Path
t=Path(__file__).resolve().parents[3]/'tasks'/Path(__file__).resolve().parents[1].name
c=t/'tests/check.py'
p=t/'environment/CONTRACT.md'
s=t/'tests/scans.py'
s.write_text(s.read_text().replace('SEED = 131881','SEED = 131881,3347227629').replace('REPLICAS = 3','REPLICAS = 6').replace('    rng = np.random.default_rng(SEED +','    block,j = divmod(j,3)\n    rng = np.random.default_rng(SEED[block] +'))
text=p.read_text().replace('12 independent hidden trains, three','24 independent hidden trains, six')
src=c.read_text()
for a,b in zip(['01914','01555','00728','00591','01520','02055','01635','00865','00604','01770','01885','02010','00854','00575','01390','02275','01753','00881','00677','02230'],['01945','01565','00748','00609','01535','02065','01632','00886','00605','01775','01905','02090','00891','00584','01390','02280','01760','00893','00680','02238']):
    src=src.replace('.'+a,'.'+b)
    text=text.replace('.'+a,'.'+b)
p.write_text(text)
c.write_text(src)
