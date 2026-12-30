from pathlib import Path
import re,math
a=Path(__file__).resolve().parent
def arr(line):
    return list(map(float,line.split('[')[1].split(']')[0].split()))
for seed in ['34911','1889936109','1747798898']:
    trial='dev' if seed=='34911' else seed
    f=(a/'pilot26'/f'oracle-{trial}-1.log').read_text()
    m=[arr(s) for s in f.splitlines() if s.startswith('regime')]
    x=[arr(s) for s in (a/'extend.log').read_text().splitlines() if s.startswith(seed+' ')]
    u=[[math.sqrt((a*a*26+b*b*10)/36) for a,b in zip(old,new)] for old,new in zip(m,x)]
    print(seed,len(u))
    print([round(math.sqrt(sum(v*v for v in vs)/len(vs)),6) for vs in zip(*u)])
    print([round(max(vs),6) for vs in zip(*u)])
