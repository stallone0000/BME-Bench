from pathlib import Path
from hashlib import sha256
import re,zipfile,subprocess,ast
base=Path(__file__).resolve().parent
root=base.parent.parent/'tasks'/base.name
banned=r'(?i)zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi.tuna|mirrors.tuna|tsinghua.edu|hf-mirror|aliyun|bioinformatics|molpif|parameter interpolation flow|arxiv|biorxiv|github|gitlab|bleach366|2507\.13762|10\.1093|AMY3|yaowei|junjie|yufan|wenkai|duanhua|zhehuan|jiacheng|chuanlong|mingyue|shuangjia|qian shi|dan teng|xia sheng|duo an|dae95cd665'
hashes=[]
for p in sorted(root.rglob('*')):
    assert not p.is_symlink()
    if not p.is_file(): continue
    path=p.relative_to(root).as_posix()
    data=p.read_bytes()
    check=[path.encode(),data]
    if p.suffix=='.npz':
        z=zipfile.ZipFile(p)
        for i in z.infolist():
            assert i.date_time==(1980,1,1,0,0,0)
            check.extend([i.filename.encode(),z.read(i)])
    if p.suffix=='.py': ast.parse(data)
    if p.suffix=='.sh': subprocess.run(['bash','-n',p],check=True)
    for item in check:
        hit=re.search(banned.encode(),item)
        assert not hit,(p,hit)
    if path.startswith('environment/') or path in ['instruction.md','task.toml']:
        hashes.append(sha256(data).hexdigest()+'  '+path)
(base/'PUBLIC-HANDOFF.md').write_text('''# Public handoff

Use the task directory as the working directory for verification. The public surface contains the instruction, task metadata and complete environment below. No task-root README or compose override. One interface smoke case. CPU only.

The task now couples four epochs, a noisy contact code and bounded distance measurements. The contract defines the joint posterior, the required eight admissible trajectories, five loss functions, four timing regimes with 768 cases each and a reversed replay. All 25 ceilings must hold. The public example checks shapes on one stationary two-atom mask. The reconstruction entry point and both signatures are unchanged.

Reviewed the public text and extracted code and scanned every task file, path and numerical archive member. No paper, author, venue, repository URL, DOI, personal account, host, internal group, shared path or mirror identifiers were found. The anonymous GPL notice points to the license in the base image. No private reports, test cases or solution files enter the image.

## SHA-256

```text
'''+'\n'.join(hashes)+'\n```\n')
subprocess.run(['sha256sum','-c','-'],cwd=root,input='\n'.join(hashes)+'\n',text=True,check=True)
