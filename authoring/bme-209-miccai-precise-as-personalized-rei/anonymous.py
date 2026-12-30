from pathlib import Path
import hashlib, socket, getpass
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
tokens = ['precise-as','precise_as','saadat','hashemi','vaseli','tsang','abolmaesumi','miccai','arxiv','doi.org','2509.02898','github','/data/shared/','/home/','prefetched','upstream-repo','http://','https://','mirror.', 'zhousongtang','hongyisen','shiqilong','spark-7873','hf-mirror','modelscope','personalized reinforcement',getpass.getuser(),socket.gethostname()]
public=[]
for p in sorted(t.rglob('*')):
    assert not p.is_symlink()
    if not p.is_file(): continue
    buf = p.read_bytes()
    for token in tokens:
        assert token.lower().encode() not in buf.lower(), (p,token)
    if p.suffix=='.py':
        compile(buf,str(p),'exec')
    if p.relative_to(t).parts[0] in ('environment','task.toml','instruction.md'):
        public.append(f'{hashlib.sha256(buf).hexdigest()}  {p.relative_to(t)}')
print('\n'.join(public))
