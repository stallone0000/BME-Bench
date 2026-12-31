from pathlib import Path
import json,sys
r=Path(__file__).parent
def scores(name):
    j=json.loads((r/name/'results.json').read_text())
    return {**j['regime_scores'],'Pooled':j['pooled_scores']}
if __name__=='__main__':
    for name in sys.argv[1:]:
        print(name)
        if not (r/name/'results.json').exists(): continue
        for k,v in scores(name).items():
            print(k,*['%.5f'%x for x in v.values()])
