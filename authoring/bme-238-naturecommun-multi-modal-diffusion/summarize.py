import re,sys
from pathlib import Path
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
def take(name):
    txt=(a/'results'/name).read_text()
    def arr(row):
        return [float(i) for i in re.search('^'+row+r' \[([^\]]+)\]',txt,re.M).group(1).split()]
    def capture(row):
        return re.search(row+r'([^\n]*)',txt).group(1)
    return arr('mean')+arr('max'),capture('real\t'),int(capture('peak=')),capture('reward=')
def limits():
    return [float(x) for x in re.findall(r'0\.(?:\d+)', (t/'tests/verify.py').read_text().split('pooled=np.array')[1].split('with tempfile')[0])]
if __name__=='__main__':
    l=limits()
    print('Limits',l)
    s=[]
    for f in sys.argv[1:]:
        x,time,peak,reward=take(f)
        print(f,time,peak,reward,x)
        print([round(100*(1-u/v),2) for u,v in zip(x,l)])
        s.append(x)
    for col in zip(*s):
        print(f'{max(col)/.85:.7f} to {min(col)/.76:.7f}    mid={(max(col)+min(col))/1.61:.7f}')
