from pathlib import Path
import json,sys
for name in sys.argv[1:]:
    lines=(Path(__file__).parent/'logs'/f'{name}.log').read_text().splitlines()
    res=next((json.loads(x) for x in lines if x.startswith('{')),None)
    if res is None:
        print(name,'pending')
        continue
    print(name,round(res['elapsed'],2),res.get('error',''))
    for fam,item in res['families'].items():
        print(fam.ljust(10),*(f"{s['loss']:.6f}" for s in item.get('scores',{}).values()))
