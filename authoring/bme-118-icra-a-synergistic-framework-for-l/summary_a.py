import json,sys,re
from pathlib import Path
def read(name):
 s=Path(__file__).with_name(name+'.log').read_text()
 d=json.JSONDecoder().raw_decode(s[s.index('{\n  "counts"'):])[0]
 d.update(sec=sum(a*float(b) for a,b in zip([60,1],re.search(r'real\s+(\d+)m([\d.]+)s',s).groups())),peak=int(s.split('peak ')[-1]),reward=float(s.split('reward ')[-1].split()[0]))
 return d
if __name__=='__main__':
 for name in sys.argv[1:]:
    d=read(name)
    print(name,d['counts'],d['sec'],d['peak'])
    for i in range(13):
        print(i,*[round(x['value'],4) for x in d['cases'] if 'value' in x and (x['name'].startswith(str(i)+'/') or i==12 and x['family']=='pooled')])
