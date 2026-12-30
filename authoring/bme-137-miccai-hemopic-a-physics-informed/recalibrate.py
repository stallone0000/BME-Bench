from check import rows,t
scores=zip(rows('calibration-dev'), rows('calibration-stress'))
# Center the two calibration measurements at 20.5 percent margin.
limits=[[round((x+y)/(2*.795),6) for x,y in zip(v,w)] for v,w in scores]
limits=limits[-1:]+limits[:-1]
p=t/'environment/CONTRACT.md'
text=p.read_text().split('| Pool |')[0]
matrix=''
for i,row in enumerate(limits):
    values=['%.6f'%v for v in row]
    matrix+=' '.join(values)+'\n'
    text+='| '+str(i or 'Pool')+' | '+' | '.join(values)+' |\n'
p.write_text(text)
(t/'tests/limits.txt').write_text(matrix)
