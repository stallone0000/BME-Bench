from summarize import read
from pathlib import Path
import sys
a=Path(__file__).resolve().parent
def table(d):
    rows=[]
    for x in d['cases']:
        if x['name'].startswith('mean_'):
            det=x['details']
            if 'mean' not in det: continue
            m,l,c,h=(det[k] for k in ['mean','mean_ceiling','max_shift','individual_ceiling'])
            rows.append((x['name'][5:],m,l,100*(1-m/l),c,h,100*(1-c/h)))
    return rows
if __name__=='__main__':
    for f in sys.argv[1:]:
        d,r,c=read(f)
        print(f,r,d['counts'], d.get('elapsed_sec'),d.get('peak_rss_mib'))
        for k,m,l,mp,c,h,cp in table(d):
            print(f'{k:<17} {m:.7g} {l:.7g} {mp:.3f}% | {c:.7g} {h:.7g} {cp:.3f}%')
