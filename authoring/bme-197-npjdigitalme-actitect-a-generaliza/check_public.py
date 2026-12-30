"""Recompute the handoff manifest only after validating the public package."""
from pathlib import Path
import hashlib
import json
import re
import tomllib
import ast
import subprocess

here = Path(__file__).resolve().parent
task = here.parents[1]/"tasks"/here.name
seed = json.loads((here/'seed_spec.json').read_text())
assert all((here/p).is_symlink() for p in ['paper.pdf','paper.txt','upstream-repo'])
assert subprocess.check_output(['git','-C',here/'upstream-repo','rev-parse','HEAD'],text=True).strip()==seed["head_sha"]
assert (task/'environment/LICENSE').read_bytes() in (here/'upstream-repo/LICENSE').read_bytes()
assert tomllib.loads((task/'task.toml').read_text()) == {
    'version':'1.0','agent':{'timeout_sec':3600},'verifier':{'timeout_sec':600},
    'metadata':{'category':'T08_BSWS','author_name':'BME-Bench','difficulty':'hard'},
    'environment':{'memory_mb':4096,'storage_mb':8192,'gpus':0,'cpus':2}}
terms = ('actitect rbdisco bertram ophey röttgen kufer merten fink kalbe hansen maetzler kapsecker reimer '
         'jonas damgaard bertelsen skjaerbaek borghammer groenewald ratti moreau sommerauer bozek '
         'npj github gitlab biorxiv arxiv doi zhousongtang shiqilong hongyisen stallone spark-7873 '
         'labdata /data/shared pypi.tuna mirrors.tuna tsinghua.edu hf-mirror aliyun 2511.05221 10.1038 '
         's41746-026-02738-8').split()+['digital medicine',seed['title'],seed['head_sha']]
manifest=[]
for p in sorted(task.rglob('*')):
    if p.is_dir():
        continue
    assert not p.is_symlink()
    content = p.read_text()
    for term in terms:
        assert term.casefold() not in content.casefold(),(p,term)
    assert not re.search(r'\bHu\b|https?://',content)
    if p.suffix=='.py':
        ast.parse(content)
    if p.suffix=='.sh':
        assert p.stat().st_mode&0o111
        subprocess.run(['bash','-n',p],check=True)
    if p.parent==task or p.is_relative_to(task/'environment'):
        manifest.append(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p.relative_to(task)))
assert len(manifest)==14,len(manifest)
(here/'PUBLIC-HANDOFF.md').write_text("""# Local handoff manifest

All public paths are relative to the task directory. SHA-256 covers every file in the Docker build context plus the instruction and task definition. The task tree was inspected as plain text including tests and solution. It contains no paper or author attribution, bibliographic identifiers, repository links, private paths, host or user identifiers, internal group names, domestic mirrors, archives or symlinks. Only one interface smoke fixture is present. The license text is the unmodified anonymous code section. See private PROVENANCE.md for restrictions before any redistribution.

```text
"""+'\n'.join(manifest)+'\n```\n')
print(len(manifest),'public files verified')
