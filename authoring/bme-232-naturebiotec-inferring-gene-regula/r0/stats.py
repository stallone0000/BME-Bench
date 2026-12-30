from pathlib import Path
pool = [.480,.498,.427,.438,.389]
caps = [[.680,.720,.654,.699,.571] if i in (3,6,7) else [.580,.600,.654,.699,.571] for i in range(1,13)]
def analyze(file):
    text=Path(file).read_text().splitlines()
    rows=[[float(x) for x in line.split()[1:6]] for line in text if len(line.split())==7 and line.split()[0].isdigit()]
    assert len(rows)==12
    avg=[sum(z)/12 for z in zip(*rows)]
    fail=[[i+1 for i,(x,c) in enumerate(zip(a,b)) if x>c] for a,b in zip(rows,caps)]
    worst=[max(s, key=lambda u:u[0]/u[1]) for s in (zip(v,k) for v,k in zip(zip(*rows),zip(*caps)))]
    return rows,avg,fail,worst
if __name__=='__main__':
    import sys
    for f in sys.argv[1:]:
        rows,avg,fail,worst=analyze(f)
        print(f,avg,fail)
        print('pool',*[round(100*(1-x/c),2) for x,c in zip(avg,pool)])
        print('worst',*[round(100*(1-x/c),2) for x,c in worst])
