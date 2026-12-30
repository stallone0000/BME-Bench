from pathlib import Path
import sys,statistics
def get(path):
    lines=Path(path).read_text().splitlines()
    nums=[[float(v) for v in s.split()[1:]] for s in lines if s.startswith('in')]
    assert len(nums)==48
    regs=[list(map(statistics.mean,zip(*nums[j:j+4])))[:5] for j in range(0,len(nums),4)]
    m,w=[[float(v) for v in s.split()[1:]] for s in lines if s.startswith(('MEAN','WORST'))]
    return m,w,regs,min(s[5] for s in nums),max(s[6] for s in nums)
if __name__=='__main__':
    for path in sys.argv[1:]:
        print(path)
        m,w,r,lo,hi=get(path)
        print('mean',m,'max',w,lo,hi)
        for i,a in enumerate(r):
            print(i,*[round(v,6) for v in a])
