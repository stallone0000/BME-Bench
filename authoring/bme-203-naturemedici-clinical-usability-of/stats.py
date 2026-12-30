import sys,json
from pathlib import Path
def results(log):
    txt=(Path(__file__).parent/'r1-logs'/(log+'.log')).read_text()
    report=json.JSONDecoder().raw_decode(txt[txt.index('{\n  "counts"'):])[0]
    return report,float(txt.split('reward ')[-1].splitlines()[0])
if __name__=='__main__':
    for file in sys.argv[1:]:
        report,reward=results(file)
        s=report['metrics']
        print(file,reward,report['counts'],{k:v for k,v in s.items() if type(v)!=list})
        if 'pooled' in s:
            print('pooled',s['pooled'])
            for j,x in enumerate(zip(*s['safety'])):
                print(j,round(min(x),6),round(max(x),6),'possible bounds',round(max(x)/.85,6),round(min(x)/.76,6))
            print('slack',[round(v,2) for v in s['pooled_headroom']],min(map(min,s['safety_headroom'])),max(map(max,s['safety_headroom'])))
