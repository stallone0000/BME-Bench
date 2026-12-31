import re,hashlib,json,tomllib
from pathlib import Path
task=Path('../../tasks')/json.load(open('seed_spec.json'))['task_id']
public=sorted([task/'instruction.md', task/'task.toml', *[p for p in (task/'environment').rglob('*') if p.is_file()]])
pattern=r'brüggemann|bruggemann|krymova|ozdemir|spiczak|kozerke|\bmora\b|manka|salzmann|demler|medical image analysis|2606\.26718|doi\b|arxiv|biorxiv|github|gitlab|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi\.tuna|mirrors\.tuna|tsinghua\.edu|hf-mirror|aliyun|latent.ode|cardiac_latent|10\.1016|104376'
for p in task.rglob('*'):
    assert not p.is_symlink()
    if p.is_file():
        s=p.read_text()
        assert not re.search(pattern,s,re.I),p
        if p.suffix=='.py': compile(s,str(p),'exec')
config=tomllib.loads((task/'task.toml').read_text())
assert 'environment' not in config['verifier'] and config['environment']['gpus']==0
assert (task/'environment/LICENSE').read_bytes()==Path('upstream-repo/LICENSE').read_bytes()
s="""# Public handoff

The public package passed the paper identifier, author, venue, remote repository URL, machine identity, path and mirror scan. The MIT notice retains the required pseudonymous copyright handle. No personal names, source citation, links, task identifier, authoring paths or compressed files appear in the payload. Only the clean interface smoke is shipped in the workspace. CPU execution uses the authorized ARM64 base and no compose override.

SHA-256 digests relative to the task root follow.

```text
"""
for p in public:
    s+=hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p.relative_to(task))+'\n'
Path('PUBLIC-HANDOFF.md').write_text(s+'```\n')
