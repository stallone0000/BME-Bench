from pathlib import Path
a=Path(__file__).resolve().parents[1]
t=a.parents[1]/'tasks'/a.name
new=['.000960','.000270','.000670','.001410','.00715'],['.00102','.000295','.00075','.001655','.00880']
for folder in (t/'tests',a/'pulse/fresh'):
    p=folder/'grade.py'
    s=(a/'pulse/frozen/grade.py').read_text()
    for name,vals in zip(['limits','caps'],new):
        line=next(l for l in s.splitlines() if l.startswith(name+' ='))
        s=s.replace(line,name+' = np.array(['+','.join(vals)+'])')
    p.write_text(s)
p=t/'environment/CONTRACT.md'
s=p.read_text()
for i,metric in enumerate(['Attenuation','Temporal','Section','Calibration','Projection']):
    line=next(l for l in s.splitlines() if l.startswith('| '+metric+' |'))
    s=s.replace(line,line.rsplit(' | ',2)[0]+' | 0'+new[0][i]+' | 0'+new[1][i]+' |')
s=s.replace('All array entries and scalars must be finite and real.', 'All array entries and scalars must be finite and real. Use integer or floating NumPy dtypes, with shape () for each scalar.').replace('One independent standard normal array','Probe order is A then AT. One independent standard normal array')
p.write_text(s)
