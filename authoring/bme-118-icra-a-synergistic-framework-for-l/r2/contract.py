from summarize import *
doc=(t/'environment/CONTRACT.md').read_text()
table=re.findall(r'\| ([.0-9]+) \| ([.0-9]+) \|$',doc,re.M)
assert len(table)==6
assert [float(a) for a,b in table]==pool
assert [float(b) for a,b in table]==run
terms=['must also be ≤ ', "D'ⱼ ≤ ", 'Sⱼ ≥ ', "W'ⱼ ≤ "]
assert [float(re.search(term+'([.0-9]+)',doc)[1]) for term in terms]==peaks
for term in ('0.76 R','0.87 C','1.02 R','1e−7 mm','1e−10 mm','560 s','600 s','14 runs','54–72','3 GiB'):
    assert term in doc
assert sorted(p.name for p in (t/'environment').glob('*.py'))==['smoke.py']
assert 'Frame(' in (t/'environment/smoke.py').read_text()
for p in (t/'solution').glob('*.inc'):
    src=p.read_text()
    compile('class Temp:\n'+src,p.name,'exec')
    assert all(s not in src for s in ['seed','/tests','/logs','/proc','/workspace','/solution','312181','8709023','768012','533446587'])
print('Contract RMS limits, hard ceilings, resource text and reference source checks passed.')
