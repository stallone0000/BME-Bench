import re
from pathlib import Path
a=Path(__file__).resolve().parent
root=a.parents[1]/'tasks'/a.name
pool=[.0336,.0835,.122,.031,.0235]
maxima=[.089,.1265,.251,.0469,.0288]
grade=root/'tests/grade.py'
contract=root/'environment/CONTRACT.md'
g=grade.read_text()
for label,x in [('LIMIT',pool),('WORST',maxima)]:
    g=re.sub('^'+label+' = .+', label+' = np.array('+str(x)+')',g,flags=re.M)
grade.write_text(g)
c=contract.read_text().split('| WT Dice loss')[0]
for k,u,v in zip(['WT Dice loss','TC Dice loss','ET Dice loss','Completion RMSE','Gradient RMSE'],pool,maxima):
    c+=f'| {k} | {u} | {v} |\n'
contract.write_text(c)
