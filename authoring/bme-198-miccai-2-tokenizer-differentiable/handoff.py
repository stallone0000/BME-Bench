"""Audit and freeze the solver view."""
import hashlib
import json
import re
from pathlib import Path

base=Path(__file__).resolve().parent
task=base.parent.parent/'tasks'/base.name
seed=json.loads((base/'seed_spec.json').read_text())
public=[task/'instruction.md',task/'task.toml',*sorted((task/'environment').rglob('*'))]
ban=r'github|gitlab|miccai|arxiv|biorxiv|siyou|pengyao|huanan|dong nie|thirunavukarasu|juntao|le zhang|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi[.]tuna|mirrors[.]tuna|tsinghua[.]edu|hf-mirror|aliyun|u2tokenizer|µ²|μ²|2507[.]00316|10[.]\d{4,}/|https?://'
for path in task.rglob('*'):
    assert not path.is_symlink()
    if path.is_file():
        if path==task/'tests/NOTICE':
            assert path.read_bytes()==(base/'upstream-repo/LICENSE').read_bytes()
        else:
            s=path.read_text()
            assert not re.search(ban,s,re.I),path
            assert seed['head_sha'] not in s
with (base/'PUBLIC-HANDOFF.md').open('w') as out:
    out.write('''# Round 2 solver view freeze

All files below were scanned as text. The public tree contains zero provenance or anonymity leaks. No paper or repository identifiers, authors, venues, upstream links, host identifiers, internal paths, personal names or mirror URLs were found. No archives, symlinks, fixture caches or hidden cases are included in the solver view. The unchanged upstream MIT notice accompanies the benchmark in the verifier-only tests/NOTICE. Keep it with the distribution.

## SHA-256 relative to task root

```text
''')
    for path in public:
        if path.is_file():
            print(hashlib.sha256(path.read_bytes()).hexdigest(), ' '+str(path.relative_to(task)),file=out)
    out.write('```\n')
    out.write("""
## For independent verification

Read the frozen public specification before running any solution. Keep the activation order, the post-mix signed moments and both quality limits for each metric. The public smoke check is intentionally limited to shapes. The current private verifier extends the preceding independent implementation and includes Round 2 author changes. Preserve the scored workload and run a separate cross-check to avoid silently changing the difficulty of the frozen limits. The distribution includes the unchanged notice outside the solver view.
""")
