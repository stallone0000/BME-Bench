import sys,json
from pathlib import Path
def read(name):
    text=Path('logs-r2/'+name+'.log').read_text()
    if 'reward ' not in text: return
    return json.JSONDecoder().raw_decode(text[text.index('{'):])[0]
if __name__=='__main__':
    for name in sys.argv[1:]:
        result=read(name)
        if not result: continue
        print(name,result['reward'],result['runtime'],result['counts'])
        for case in result['cases'][:11]:
            if not case['passed']: print(case['name'],case['detail'][:120])
        for r,axes in result['summary_metrics'].items():
            print(r,' '.join(f"{item['value']:.6f}" for item in axes.values()))
