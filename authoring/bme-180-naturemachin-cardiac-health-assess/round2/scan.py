from pathlib import Path
import ast,re,struct
base=Path('frozen')
files=sorted(p for p in base.rglob('*') if p.is_file())
assert len(files)==15
pattern=r'github|gitlab|http[s]?://|zhousong|shiqilong|hongyisen|spark-|/data/|/home/|CSFM|arxiv|doi\.org|naturemachin|bme-180|mirror|modelscope|guxiao|cardiac health assessment'
for f in files+[Path('handoff.md')]:
    if f.suffix=='.npy':
        b=f.read_bytes()
        assert b[:8]==b'\x93NUMPY\x01\x00'
        i=10+struct.unpack('<H',b[8:10])[0]
        head=ast.literal_eval(b[10:i].decode())
        assert head=={'descr':'<f4','fortran_order':False,'shape':(56149,)} and len(b)-i==4*56149
        print(f.name,head)
        continue
    s=f.read_text()
    assert not re.search(pattern,str(f)+'\n'+s,re.I),f
    if f.suffix=='.py': ast.parse(s)
up=Path('../upstream-repo/network/model.py').read_text()
pub=Path('frozen/environment/network/model.py').read_text()
assert pub[pub.index('class ChannelWiseLinear'):pub.index('class DenseHead')].rstrip() in up
print('Matched upstream ChannelWiseLinear after newline normalization, commit',Path('../upstream-repo/.git/refs/heads/main').read_text().strip())
print(len(files),'task files plus handoff scanned, no matches')
