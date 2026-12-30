"""Extract just the ten source-changing commands from the archived rollout."""
import json, sys, re
from pathlib import Path
lines = Path(sys.argv[1]).read_text().splitlines()
for i in [46,53,62,111,127,161,189,207,218,235]:
    s = json.loads(lines[i])['payload']['input'].split('`')[1]
    assert '$'+'{' not in s
    s = re.sub(r'\\(.)',lambda m: {'n':'\n','t':'\t','r':'\r'}.get(m[1],m[1]),s)
    s = s.split('\ncat > /tmp')[0].split('\ng++')[0].split('\npython3 smoke')[0]
    print('\n'.join(l for l in s.splitlines() if not l.startswith(('cp ','sed -i '))))
