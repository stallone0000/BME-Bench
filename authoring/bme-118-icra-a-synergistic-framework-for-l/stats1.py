import json,re,sys
from pathlib import Path
folder=Path(__file__).parent/'r1'
def read(name):
    s=(folder/(name+'.log')).read_text()
    data=json.JSONDecoder().raw_decode(s[s.index('{'):])[0]
    t=re.search(r'real\s+(\d+)m([.\d]+)s',s)
    return data['cases'],int(t[1])*60+float(t[2]),float(s.split('reward ')[-1].split()[0])
def vals(c):
    return list(c['rms'].values())+[c['min_gap'],c['max_tip'],max(c['dose'])]+list(c['max_fractions'].values())
def worst(cases):
    r=[vals(c) for c in cases[:-1]]
    a=list(map(max,zip(*r)))
    a[6]=min(c[6] for c in r)
    return a
def show(x):
    return ' '.join('%7.4f'%v for v in x)
if __name__=='__main__':
 for name in sys.argv[1:]:
    try: cs,t,r=read(name)
    except Exception as e: print(name,e);continue
    print(name,t,r)
    if 'rms' not in cs[-1]: print(cs[-1]);continue
    print('       body     tip   speed     acc    heat     aim     gap    peak    dose    trim    rate     cmd')
    for c in cs[:-1]:
        print('%2d'%c['run'],show(vals(c)),*c['failures'])
    print('max', show(worst(cs)))
    print('avg', show(cs[-1]['rms'].values()))
