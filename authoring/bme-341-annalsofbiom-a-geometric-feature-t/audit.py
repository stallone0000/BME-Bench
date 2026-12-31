from pathlib import Path
import json,hashlib,sys,re
def read(d):
    return json.loads(Path(d,'results.json').read_text())
limits = [.059,.0148,.0195,.0155,.0231]
caps = [.064,.0166,.02425,.02075,.033]
def group(d):
    r=read(d)
    return r['pooled'] + list(map(max,zip(*r['regimes']))) + [r['worst'][0],1-r['worst'][1],r['worst'][2]]
def summary(d):
    g=group(d)
    for x,y in zip(g,limits+caps+[.112,.50,1.80]):
        print('%.7f %.7f %.3f%%'%(x,y,100*(1-x/y)))
if __name__=='__main__':
    for d in sys.argv[1:]:
        print(d)
        summary(d)
