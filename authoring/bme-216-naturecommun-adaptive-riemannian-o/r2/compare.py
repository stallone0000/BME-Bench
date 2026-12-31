from pathlib import Path
import json,sys,statistics
def data(name):
    r=json.loads((Path(__file__).parent/name/'results.json').read_text())
    return {c['name'][4:]:c['value'] for c in r['cases'] if 'value' in c}
def byblock(data):
    return {s[:-2]:[v for k,v in data.items() if k[:-2]==s[:-2]] for s in data if s.endswith('_A')}
def show(d,prec):
    for scope,row in byblock(d).items():
        print(f'{scope:12}',*(f'{x:8.{prec}f}' for x in row))
if __name__=='__main__':
    ref=data(sys.argv[1])
    show(ref,6)
    for other in sys.argv[2:]:
        print(other)
        b=data(other)
        show({k:100*(b[k]/v-1) for k,v in ref.items()},2)
