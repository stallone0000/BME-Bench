from pathlib import Path
import re,ast
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
def limits():
    text=(t/'tests/scans.py').read_text()
    return [ast.literal_eval(re.search('^'+key+r' = (?:np.array\()?(.+?\])',text,re.M)[1]) for key in ('NAMES','MEAN','MAX')]
if __name__=='__main__':
    names,mean,maximum=limits()
    p=t/'environment/CONTRACT.md'
    text=p.read_text()
    for name,m,v in zip(names,mean,maximum):
        text,n=re.subn(r'^\| '+name.title()+r' \| .*$',f'| {name.title()} | {m} | {v} |',text,flags=re.M)
        assert n==1
    p.write_text(text)
