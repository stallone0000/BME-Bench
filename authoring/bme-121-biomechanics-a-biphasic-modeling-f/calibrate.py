import re,json,sys
from pathlib import Path
here=Path(__file__).resolve().parent
root=here.parents[1]/'tasks'/here.name
data=json.JSONDecoder().raw_decode((here/'logs'/sys.argv[1]).read_text())[0]
values=[c['errors'] for c in data['cases'][1:13]]
contract=root/'environment/CONTRACT.md'
grader=root/'tests/grade.py'
s=contract.read_text()
g=grader.read_text()
means=[]
peaks=[]
for key in values[0]:
    col=[row[key] for row in values]
    mean=f'{sum(col)/12/.805:.3g}'
    peak=f'{max(col)/.805:.3g}'
    means.append(mean)
    peaks.append(peak)
    s=re.sub(r'(\| '+key.title()+r' \| [^|]*\|).*',r'\1 '+mean+' | '+peak+' |',s)
for k,v in [('mean',means),('peak',peaks)]:
    g=re.sub('^'+k+'=.*',k+'=['+', '.join(v)+']',g,flags=re.M)
contract.write_text(s)
grader.write_text(g)
print(means,peaks)
