import hashlib
import re
from pathlib import Path
a=Path(__file__).resolve().parent
task=a.parents[1]/'tasks'/a.name
public=sorted([task/'instruction.md',task/'task.toml',*(task/'environment').rglob('*')])
forbidden=re.compile(r'kildea|rios.ibacache|manalad|o.sullivan|poon|galarneau|khriguian|shenouda|medical physics|acm2|arxiv|biorxiv|\bdoi\b|git(hub|lab)|shiqilong|zhousongtang|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi.tuna|mirrors.tuna|tsinghua.edu|hf-mirror|aliyun|quantification of head|hngeonatomy|2507\.13630|0a713611',re.I)
for p in task.rglob('*'):
    if p.is_dir():
        continue
    assert not p.is_symlink()
    assert not forbidden.search(str(p.relative_to(task))+'\n'+p.read_text()), p
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
lines=['# Public handoff for Round 1', '',
       'The extension receives one scan at a time. The host commits that scan before sending the next one. Only earlier returned surfaces travel with the current observation. Use CONTRACT.md for the complete interface, acquisition assumptions, time and memory budgets, course weighting, upper-tail definitions and dual acceptance limits.', '',
       'Review the six measurements on a single committed sequence. Check planning coordinates after slice-dependent setup, keep all missing sectors in the errors and evaluate area trends at every acquired endpoint from fraction 5. The public smoke uses a single cylinder and checks the interface only.', '', 'ARM64 CPU package. All task files passed the source and host identity scan. Public review found no paper title, personnel, venue, identifiers, source links, host paths or mirror addresses. The unmodified GPLv3 text is included. No archives or symlinks ship in the task. Only the interface smoke is copied into the image. The solution and verifier remain outside the build context.', '', 'SHA-256 relative to the task root', '', '```']
lines += [sha(p)+'  '+str(p.relative_to(task)) for p in public if p.is_file()]
(a/'PUBLIC-HANDOFF.md').write_text('\n'.join(lines+['```','']))
