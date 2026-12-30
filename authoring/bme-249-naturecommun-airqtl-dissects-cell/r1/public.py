from pathlib import Path
import re
root = Path(__file__).resolve().parent
task = root.parents[2]/"tasks"/root.parent.name
scan = re.compile(r'airqtl|grnlab|wang\b|lingfei|nature\s*commun|biorxiv|10\.1038|10\.1101|github\.com|arxiv|https?://|/data/shared|/home/|hongyisen|shiqilong|spark-7873|labdata|hf-mirror|modelscope|bme-249|jms\b',re.I)
for f in task.rglob('*'):
    assert not f.is_symlink()
    if f.is_file():
        data=f.read_text()
        assert '\x00' not in data
        assert not scan.search(data), f
manifest = [l for l in (root/'frozen.sha256').read_text().splitlines() if l.split()[1].startswith(('environment/','instruction.md','task.toml'))]
assert len(manifest)==8
(root.parent/'PUBLIC-HANDOFF.md').write_text("""# Public handoff

The eight files below comprise the complete public specification and build context. Paths are relative to the task root. The image contains a single small shape check, the two editable modules, the fixed driver and the contract. No downloads or additional fixtures are needed. The task configuration parses with Harbor 0.28.0 and requests two CPU cores and zero GPUs.

Keep the assigned task directory name, private attribution, license, reference implementation and evaluation files outside the solver view. Retain the original license in the complete distribution. The public files and private task tree were checked for bibliographic and project identifiers, machine and account names, internal paths, repositories, mirrors and URLs. The tree has no links or binary payloads.

## SHA-256

```
""" + '\n'.join(manifest) + '\n```\n')
