import re, sys
from pathlib import Path

def array(s):
    return [float(t) for t in s.split()]


def load(name):
    raw = Path(name+'.log').read_text()
    rows = re.findall(r'^(\d+) \[([^\]]+)\] inversions (\d+) (\d+)',raw,re.M)
    assert len(rows) == 12, name
    mean,worst,bad,total = re.search(r'pool \[([^\]]+)\] worst \[([^\]]+)\] reversals (\d+) (\d+)',raw).groups()
    t,m = re.search(r'seconds ([\d.]+) peak bytes (\d+)',raw).groups()
    return array(mean),array(worst),int(bad),int(total),float(t),int(m),float(raw.strip().splitlines()[-1]), [array(v) for i,v,_,_ in rows]


def fmt(vals):
    return ' | '.join(f'{v:.8f}' for v in vals)


def margins(vals, caps):
    return ' | '.join(f'{100*(1-v/c):.2f}%' for v,c in zip(vals,caps))

task = Path('../../tasks')/Path.cwd().name
caps = [array(x.replace(',',' ')) for x in re.findall(r'= np.array\(\[([\d., ]+)\]\)',(task/'tests/grade.py').read_text())]
names = ['nop','standalone_bypass','decoupled_or_static','joint_svd','strong_competent_baseline']
if __name__=='__main__':
    for name in sys.argv[1:]:
        result = load(name)
        print(name,margins(result[0],caps[0]),margins(result[1],caps[1]),result[6])
