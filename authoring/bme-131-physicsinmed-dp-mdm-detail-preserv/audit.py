from pathlib import Path
import hashlib, re, tomllib
a = Path(__file__).resolve().parent
t = a.parents[1]/'tasks'/a.name
check = re.compile(r'zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi\.tuna|mirrors\.tuna|tsinghua\.edu|hf-mirror|aliyun|github|gitlab|arxiv|biorxiv|10\.1088|add83a|yqx7150|DP.MDM|geng|qiegen|nanchang|physics in medicine|detail.preserving MR|Mengxiao|Jiahao|Xiaolin|Qiqing|Dong Liang|Ran Hong|\bLiu\b|\bZhu\b|e0e75f33|2405\.05763',re.I)
public = []
n=0
for path in sorted(t.rglob('*')):
    assert not path.is_symlink()
    if not path.is_file():
        continue
    n+=1
    name=path.relative_to(t).as_posix()
    text=path.read_text()
    assert not check.search(name+'\n'+text),name
    assert all(x.startswith('http://www.apache.org/licenses/') for x in re.findall('https?://[^ ]*',text))
    if path.suffix in ('.py','.inc'):
        compile(text,name,'exec')
    if name.startswith('environment/') or name in ('instruction.md','task.toml'):
        public.append(hashlib.sha256(path.read_bytes()).hexdigest()+'  '+name)
config=tomllib.loads((t/'task.toml').read_text())
assert 'environment' not in config['verifier'] and config['environment']['gpus']==0
assert len(public)==11
(a/'PUBLIC-HANDOFF.md').write_text(f"""# Public handoff for Round 1

The {len(public)} public files are listed below relative to the task root. SHA-256 covers their exact bytes. The identifier, citation and source mapping stay in private records. The scan of all {n} task files, including the solution and verifier, found zero paper provenance or host anonymity leaks. I checked names and decoded contents for personal and machine identifiers, private paths, mirrors, article and repository identifiers, URLs and author names. The only URLs are Apache license links. The non-commercial notice and anonymous Apache attribution remain. No archives, symlinks, binary payloads or cached modules are present.

The synchronized scanner takes one four-echo train per call. The contract specifies the signal, ordered snapshots, both extension interfaces, five pooled means, four sets of train maxima and the replay and resource rules. The image copies only the environment. One tiny interface smoke fixture is public. The private evaluator and reference must be injected separately. CPU execution needs no compose override.

```text
"""+'\n'.join(public)+'\n```\n')
print(n,'task files checked,',len(public),'public digests')
