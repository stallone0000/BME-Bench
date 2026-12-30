from pathlib import Path
a=Path(__file__).resolve().parent
d=a.parents[1]/'tasks'/a.name
caps=[[.399,.444,.395,.764,1.220],[.379,.484,.370,.428,.611],[.424,.532,.441,.731,.996],[.388,.460,.401,.685,1.151],[.392,.474,.396,.644,.982]]
f=d/'environment/CONTRACT.md'
p=f.read_text()
p=p[:p.index('| Rest |')]+''.join('| '+name+' | '+ ' | '.join(f'{v:.3f}' for v in row)+' |\n' for name,row in zip(('Rest','Elevated adaptation','Prolonged inhibition','Fast excitation','Pooled'),caps))
f.write_text(p)
f=d/'tests/verify_blind.py'
s=f.read_text()
s=s[:s.index('LIMITS = np.array([')]+'LIMITS = np.array([\n'+''.join('    '+repr(row)+',\n' for row in caps)+s[s.index('], dtype=np.float64)'):]
f.write_text(s)
