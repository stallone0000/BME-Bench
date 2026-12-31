"""Private release audit and public file manifest."""
from pathlib import Path
import hashlib
import re
import tomllib
import ast

here = Path(__file__).resolve().parent
task = here.parents[1]/'tasks'/here.name
deny = re.compile(rb'singlem|single.channel large EEG|Jamiyan|Sukhbaatar|Satoshi|Imamura|Ibuki|Inoue|Shoya|Murakami|Kazi|Mahmudul|Hassan|Seungwoo|Seungwoo\s+Han|Ingon|Toshihisa|Chanpornpakdi|Tanaka|IEEE|jbhi|10\.1109|arxiv|biorxiv|2509\.17920|github|gitlab|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi\.tuna|mirrors\.tuna|tsinghua\.edu|hf-mirror|aliyun|https?://', re.I)
manifest=[]
for p in sorted(task.rglob('*')):
    assert not p.is_symlink()
    if not p.is_file():
        continue
    blob = p.read_bytes()
    assert not deny.search(blob),p
    # A three-letter surname can occur inside one of the 3.27 million floats.
    # Check it in text and verify every binary byte against the release export.
    if p.name == 'weights.bin':
        assert hashlib.sha256(blob).hexdigest() == (here/'results/repair/export.log').read_text().split()[-1]
    else:
        assert not re.search(rb'\bHan\b',blob,re.I),p
    assert not deny.search(str(p.relative_to(task)).encode()),p
    assert p.suffix not in ['.pyc','.zip','.gz','.pt']
    if p.suffix=='.py':
        ast.parse(blob)
    if p.suffix=='.toml':
        tomllib.loads(blob.decode())
    rel = str(p.relative_to(task))
    if rel in ['instruction.md','task.toml'] or rel.startswith('environment/'):
        manifest.append(hashlib.sha256(blob).hexdigest()+'  '+rel)
assert (task/'environment/docker-compose.yaml').read_bytes()==(here.parents[1]/'base-images/compose-templates/docker-compose.gpu.yaml').read_bytes()
assert (task/'environment/LICENSE').read_bytes()==(here/'upstream-repo/LICENSE').read_bytes()
assert len(manifest)==10
(here/'PUBLIC-HANDOFF.md').write_text("""# Round 2 public handoff

Build the ARM64 environment with the existing GPU template. The two public methods, decoder, weights and smoke input retain their original interfaces. Use the contract as the acceptance specification. The transmitter sees only the conditioned electrode after unmarked register offsets and page-dependent lane gain errors. Each decoded packet serves both grids under either polarity. Apply the per-trace worst sign separately at each offset before aggregating feature error. Check six pooled limits, all six limits in every recording regime and the per-call forward-view budget. The one-tone smoke check covers interfaces only. All numerical quality requirements are in CONTRACT.md.

SHA-256 paths are relative to the task root. The complete task tree, including private solution and verifier files and the raw float32 weight file, passed the identity, URL, author, publication, host, username, path, group and mirror scan. No paper title, citation, author name or repository link is present. The required MIT organizational copyright notice remains intact. No embedded archive, pickle metadata or source symlink is shipped. The GPU reservation template is byte-identical to the authorized version. Only one public interface smoke input is included.

```text
"""+'\n'.join(manifest)+'\n```\n')
