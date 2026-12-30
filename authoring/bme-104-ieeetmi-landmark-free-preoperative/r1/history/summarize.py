from pathlib import Path
import json,sys,math,statistics as stats,re
def summarize(s):
    def avg(rows):
        return [stats.mean(col) for col in zip(*rows)]
    def maxima(rows):
        return [max(col) for col in zip(*rows)]
    def display(x):
        print(' '.join(f'{v:.6f}' for v in x))
    display(avg(s))
    display(maxima([avg(s[i:i+15]) for i in range(0,len(s),15)]))
    display(maxima([avg(s[i:i+5]) for i in range(0,len(s),5)]))
    display(maxima(s))
if __name__=='__main__':
    for name in sys.argv[1:]:
        p=Path(__file__).with_name(name)
        print(p.name)
        if p.suffix=='.log':
            s=[[float(v) for v in line.split()] for line in re.findall(r'^\d+ \d \[([^\]]+)\]',p.read_text(),re.M)]
        else:
            j=json.loads(p.read_text())
            print(j['counts'],j['families'])
            s=[list(c['metrics'].values()) for c in j['cases'] if c['name'].count('/')==2 and c.get('metrics')]
        if s:
            summarize(s)
