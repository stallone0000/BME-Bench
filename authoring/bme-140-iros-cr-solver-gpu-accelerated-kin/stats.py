from pathlib import Path
import re
def read(name):
    text = Path(name+'.txt').read_text()
    def extract(s):
        return [float(x) for x in s.split()]
    rows = []
    for line in text.splitlines():
        if line.startswith('case'):
            fields = re.findall(r'\[([^]]*)\]',line)
            assert len(fields)==4,line
            rows.append([extract(x) for x in fields])
    digest=re.search('replay sha256 (.*)',text)
    pool=re.search(r'pool \[([^]]*)\]',text)
    runtime,mem=map(int,re.search(r'duration_ns (\d+) peak_bytes (\d+)',text).groups())
    reward=float(re.search(r'reward (\d\.\d)',text)[1])
    return rows,extract(pool[1]) if pool else [],digest[1] if digest else None,runtime/1e9,mem/2**20,reward

def aggregate(label):
    rows,pool,_,_,_,_ = read(label)
    assert len(rows)==12
    local=[max(col) for col in zip(*(r[0] for r in rows))]
    hard=[(min if i in (4,5) else max)(col) for i,col in enumerate(zip(*(r[1] for r in rows)))]
    return pool + local + hard
limits=[.90,.725,1.13,3.32,15,1.28,.88,1.39,4.68,24.4,1.86,1.86,3.9,13.7,.54,.54,2.26,1.59]
names=['P4 mm','R4 deg','V RMS mm/s','A RMS mm/s²','J RMS mm/s³']
names=['Pool '+x for x in names]+['Worst scan '+x for x in names]+['Max U rad','Max Q rad','Peak speed mm/s','Peak acceleration mm/s²','Minimum world gap mm','Minimum self gap mm','Peak position mm','Peak orientation deg']
def table(labels):
    out=[]
    for i,(name,cap,*row) in enumerate(zip(names,limits,*(aggregate(s) for s in labels))):
        low=i in (14,15)
        fields=[name,('≥ ' if low else '≤ ')+str(cap)]
        for v in row:
            slack=100*(v/cap-1 if low else 1-v/cap)
            fields.extend([f'{v:.6f}',f'{slack:.2f}%'])
        out.append('| '+' | '.join(fields)+' |')
    return '\n'.join(out)

if __name__=='__main__':
    print(table(['dev1','prior1','fresh1']))
