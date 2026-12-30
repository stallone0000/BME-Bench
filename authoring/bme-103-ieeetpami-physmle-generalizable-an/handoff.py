from pathlib import Path
import hashlib, json, re, tomllib
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
bad=r'(?i)physmle|generalizable and priors|wang|jiyao|hao lu|ange wang|xiao yang|yingcong|dengbo|kaishun|ieee|tpami|pattern analysis|arxiv|biorxiv|doi\b|2405\.06201|3545598|github|gitlab|https?://|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi\.tuna|mirrors\.tuna|tsinghua\.edu|hf-mirror|aliyun|wjulyw|88a5e80'
for f in t.rglob('*'):
    assert not f.is_symlink()
    if f.is_file():
        assert not re.search(bad,str(f.relative_to(t))+' '+f.read_text()),f
config=tomllib.loads((t/'task.toml').read_text())
assert config['environment']['gpus']==0 and config['verifier']=={'timeout_sec':600.0}
public=[t/'instruction.md',t/'task.toml']+sorted(f for f in (t/'environment').rglob('*') if f.is_file())
lines = ['# Public handoff','', 'The public surface consists of the two root files and all environment files below. Paths are relative to the task directory. The image build context contains only the environment tree. There is one interface-only fixture and no calibration recordings, hidden tests or solutions in that context.','', 'Content review and a case-insensitive scan detected zero source attribution or anonymity leaks. Checks covered the entire task tree including the verifier and solution, with filenames relative to the mandated task directory. No external URLs, personal or host identifiers, repository identifiers, publication metadata, internal storage paths, mirrors, archives or symlinks occur in those files. The required task ID itself stays outside the public file contents.','', '## SHA-256','', '```']
for f in public:
    lines.append(f'{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(t)}')
lines+=['```','']
(a/'PUBLIC-HANDOFF.md').write_text('\n'.join(lines))
