import hashlib, ast, tomllib, json, re
from pathlib import Path
a=Path(__file__).resolve().parent
spec=json.loads((a/'seed_spec.json').read_text())
t=a.parents[1]/'tasks'/spec['task_id']
denied = [spec['title'],spec['venue'],'more-brain','yuxiang','yanteng','tianyang','xiao wang','xi xiao','calhoun','2505.15946','arxiv','biorxiv','github','gitlab','doi.org','doi:','zhousongtang','shiqilong','hongyisen','stallone','spark-7873','labdata','/data/shared','pypi.tuna','mirrors.tuna','tsinghua.edu','hf-mirror','aliyun','https://','http://']
public=[]
for f in sorted(t.rglob('*')):
    assert not f.is_symlink()
    if f.is_dir(): continue
    b=f.read_bytes()
    s=b.decode()
    for token in denied:
        assert token.lower() not in s.lower(), (f,token)
    assert '\x00' not in s
    if f.suffix=='.py': ast.parse(s)
    if f.suffix=='.toml': tomllib.loads(s)
    if f.parent==t or f.parent==t/'environment':
        public.append(f'{hashlib.sha256(b).hexdigest()}  {f.relative_to(t)}')
out='''# Public handoff · Round 2

Use only instruction.md, task.toml and environment/ for the public package. CONTRACT.md specifies the three adapter methods, all physiological and scanner equations, hard checks, accuracy thresholds and resource budgets. The small smoke fixture checks the interface only.

The task is one offline reconstruction. Test runs are chronological. Carry slow vascular load through the terminal event and rest into the next run. Fast adaptation and response kernels restart. Delayed transport follows the source vascular class. The two navigator choices are latent. The six accuracy axes include pre-event slow load and clean tissue BOLD before scanner mixing. Compare all six pooled means and the worst of six regime means per axis. Each regime contains four subjects. Use the original frozen probe to evaluate the returned field and the true field with the same query. Check the separate component call and replay as specified in the contract.

All public files are listed below relative to the task root. The review covered the instructions, metadata, build context, code and smoke fixture. No source citation, paper identity, author, upstream URL, host identity, internal path or mirror URL was found. A separate whole-tree text scan also covered the private solution and tests. There are no archives, binaries or symlinks under the task. Keep the task slug, private authoring notes, controls, logs, solution and tests out of the agent workspace.

## SHA-256

```text
'''+ '\n'.join(public)+'\n```\n'
(a/'PUBLIC-HANDOFF.md').write_text(out)
print(out)
