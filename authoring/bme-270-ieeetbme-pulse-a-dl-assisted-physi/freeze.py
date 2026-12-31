from pathlib import Path
import hashlib
t=Path('tasks')/Path(__file__).parent.name
with (t/'tests/frozen').open('w') as file:
    for name in ['engine.py','model_utils.py','models.py']:
        b=(t/'environment'/name).read_bytes().split(b'# Extension boundary')[0]
        print(hashlib.sha256(b).hexdigest(),name,file=file)
