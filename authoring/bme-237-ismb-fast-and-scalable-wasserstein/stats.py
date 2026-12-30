from pathlib import Path
import runpy,json,re
read=runpy.run_path('read-results.py')['read']
logs=Path('logs-r2')
seeds=json.loads((logs/'seeds.json').read_text())
names=list(seeds)+['r1_winner','strong_competent_baseline','decoupled_or_static','standalone_bypass','nop']
def elapsed(n):
    return int(re.search(r'elapsed_ms (\d+)',(logs/(n+'.log')).read_text())[1])/1e3
def margins(d):
    return [v['headroom_pct'] for row in d['summary_metrics'].values() for v in row.values()]
if __name__=='__main__':
    for name in names:
        if (logs/(name+'.log')).exists() and (d:=read(name)):
            print(name,d['reward'],d['counts']['pass'],elapsed(name),d['runtime'])
            if not d['summary_metrics']:continue
            print('min/max',min(margins(d)),max(margins(d)))
            for r,row in d['summary_metrics'].items():
                for m,v in row.items():
                    if name in seeds and not 15<=v['headroom_pct']<=24:print('outside',r,m,v)
