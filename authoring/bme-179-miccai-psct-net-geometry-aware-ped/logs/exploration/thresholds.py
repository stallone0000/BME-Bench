from pathlib import Path
import re
caps=[.0386,.0617,.0676,.054,.02115,.0236]
local=[.0455,.0875,.093,.064,.026,.0283]
f=Path('tests/evaluate.py')
s=f.read_text()
for k,v in [('cap',caps),('worst',local)]:
    s=re.sub('    '+k+r' = np.array\(.*','    '+k+' = np.array('+repr(v)+')',s)
f.write_text(s)
f=Path('environment/CONTRACT.md')
s=f.read_text().split('| Volume |')[0]
for k,m,u,v in zip(['Volume','Local excess bone','Local missing bone','Edges','Measured directions','Withheld direction'],['R(X,T)','L(X−T)','L(T−X)','R(E(X),E(T))','R(A(X),A(T))','R(B(X),B(T))'],caps,local):
    s+=f'| {k} | {m} | {u} | {v} |\n'
f.write_text(s)
