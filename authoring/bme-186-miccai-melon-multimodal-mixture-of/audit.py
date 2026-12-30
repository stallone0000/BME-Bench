import hashlib, re, pathlib, json
a = pathlib.Path(__file__).resolve().parent
task = a.parents[1] / "tasks" / a.name
s = json.loads((a/"seed_spec.json").read_text())
pattern = re.compile(r'melon|iheallab|zhang|contreras|sena\b|davidson|yuanfang|ziyuan|guan\b|tezcan|ozrazgat|loftus|nerella|bihorac|rashidi|miccai|arxiv|biorxiv|\bdoi\b|github|gitlab|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi.tuna|mirrors.tuna|tsinghua.edu|hf-mirror|aliyun|2503\.11695|'+s['head_sha'],re.I)
rows=[]
for f in sorted(task.rglob('*')):
    assert not f.is_symlink()
    if f.is_file():
        match=pattern.search(f.name+'\n'+f.read_text())
        if match:
            raise ValueError((f,match.group()))
        name=f.relative_to(task).as_posix()
        if name.startswith("environment/") or name in ["instruction.md","task.toml"]:
            rows.append(hashlib.sha256(f.read_bytes()).hexdigest()+"  "+name)
print(len(rows), 'public files')
(a/'PUBLIC-HANDOFF.md').write_text("""# Round 1 public file inventory

Use `instruction.md`, `task.toml` and the files under `environment/` for independent implementation. `environment/CONTRACT.md` specifies the qualification criteria. The smoke script checks one short call for array shape, dtype and finiteness.

Paths relative to the task directory. SHA-256 over file bytes. All files under the task, including private tests and reference code, were scanned. No paper identity, author, venue, identifier, repository URL, host identity, local absolute shared path or prohibited mirror was found. The anonymous GPL notice and license are retained. No archives or external links to source trees are packaged.

```text
"""+'\n'.join(rows)+'\n```\n')
