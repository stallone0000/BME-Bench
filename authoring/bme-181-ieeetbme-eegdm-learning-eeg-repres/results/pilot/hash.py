from pathlib import Path
import json, hashlib
Path('tests/core.json').write_text(json.dumps({
    name:hashlib.sha256(Path(f'environment/{name}.py').read_bytes().split(
        b'    # BEGIN SUBMISSION\n')[0]).hexdigest()
    for name in ('model','gaussian_diffusion','engine','worker')},indent=2)+'\n')
