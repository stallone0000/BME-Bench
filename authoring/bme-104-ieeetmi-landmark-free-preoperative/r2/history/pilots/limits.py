from pathlib import Path
task=Path('tasks')/Path(__file__).resolve().parents[1].name
limits=[[1.590,1.657,1.710],[.111,.113,.116],[.0845,.086,.088],
        [.0825,.084,.0855],[.355,.359,.365],[.109,.117,.128]]
p=task/'tests/views.py'
s=p.read_text()
p.write_text(s[:s.index('limits =')]+'limits = np.array('+repr(limits)+')\n'+s[s.index('metrics ='):])
p=task/'environment/CONTRACT.md'
s=p.read_text()
rows=s.split('Each patient maximum |\n')[1].splitlines()[1:7]
for row,lim in zip(rows,limits):
    s=s.replace(row,row.split('|')[0]+'|'+row.split('|')[1]+'| '+' | '.join(map(str,lim))+' |')
s=s.replace('Decoys substitute an unrelated source vector.', 'Decoys substitute a randomly chosen source vector.').replace('Z* in mm','Zτ in mm').replace('sτ D = Z*','sτ D = Zτ').replace('triangle connectivity are fixed.', 'triangle connectivity are fixed. The adapter concatenates the returned entries in the stated order, flattening in row-major order to 1,630 little-endian float64 numbers. The process must exit normally after the last reply.')
p.write_text(s)
