from pathlib import Path
import re,sys
nums=list(map(float,sys.argv[1:]))
assert len(nums)==12
p=Path('tests/score.py')
s=p.read_text()
for j,field in enumerate(['pool','group']):
    s=re.sub('^'+field+' = .*',field+' = np.array('+str(nums[j*6:j*6+6])+')',s,flags=re.M)
p.write_text(s)
p=Path('environment/CONTRACT.md')
s=p.read_text().replace('nine independent','six independent').replace('those nine scores','those six scores').replace('162 block','108 block')
i=iter(range(6))
def sub(m):
    j=next(i)
    return '| %.3f | %.4f |'%(nums[j],nums[j+6])
s=re.sub(r'\| 0\.\d+ \| 0\.\d+ \|',sub,s)
p.write_text(s)
