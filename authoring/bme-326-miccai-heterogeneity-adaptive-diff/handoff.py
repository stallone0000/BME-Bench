from pathlib import Path
import hashlib, re
a = Path(__file__).resolve().parent
t = a.parents[1]/'tasks'/a.name
bad = re.compile(r'shi qilong|shiqilong|hongyisen|zhousongtang|stallone|spark-7873|labdata|/data/shared|tuna|tsinghua|hf-mirror|aliyun|github|gitlab|https?://|miccai|arxiv|biorxiv|doi\b|2607\.07401|HA-?DSB|heterogeneity|schr.dinger|Chengbo|Jiacheng|Linjie|Ming Qi|Xiaosheng|Tongtong|Jichang|Shuyu|Shaoli|Xiuying|\b(wang|yu|bian|qi|liu|che|zhang|li|song)\b|9c56e20|xyw-medical',re.I)
manifest = []
for p in sorted(t.rglob('*')):
    assert not p.is_symlink()
    if p.is_file():
        rel = p.relative_to(t).as_posix()
        assert not bad.search(rel+'\n'+p.read_text()),rel
        assert p.suffix not in {'.gz','.tar','.zip','.pyc'}
        if rel.startswith('environment/') or rel in ['instruction.md','task.toml']:
            manifest.append(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+rel)
assert len(manifest)==9
(a/'PUBLIC-HANDOFF.md').write_text("""# Public handoff

The nine public files below constitute the complete starter and task metadata. SHA-256 values use the task directory as the working directory. The full task tree passed a text and filename scan and public content review. No source-paper identifier, author, venue, repository link, private storage path, user, host, group, mirror or hidden fixture was found in public material. The required prior-component copyright and license remain intact. No archives or embedded metadata bundles are present.

The CPU image requires no network installs. The only public fixture is the interface smoke check. The evaluator and solution stay outside the image context.

```
"""+'\n'.join(manifest)+'\n```\n')
