from pathlib import Path
import json,sys
def cases(n):
    r=json.loads(Path('runs',n,'results.json').read_text())
    print(n,r['counts'],r['seconds'])
    return r['cases']
def tab(n):
    c=cases(n)
    print([m['value'] for m in c[:3]])
    for i in range(3,len(c),5):
        print(c[i]['family'],*(f"{m['value']:.7f}" for m in c[i:i+5]),'  ',*(f"{100*(1-m['value']/m['limit']):.2f}" for m in c[i:i+5] if m['limit']))
if __name__=='__main__':
    for n in sys.argv[1:]: tab(n)
