"""Replay just the archived source edits. Use only on the reviewed transcript."""
import json, hashlib, pathlib, re, sys
a = pathlib.Path(__file__).resolve().parent
src = pathlib.Path(sys.argv[1])
d = json.loads(src.read_text())['steps']
print('trajectory',hashlib.sha256(src.read_bytes()).hexdigest())
def cmd(i):
    code = d[i]['tool_calls'][0]['arguments']['input'].split('`')[1]
    assert '${' not in code
    return code.replace(chr(92)*2, chr(92))
files = dict(re.findall(r"cat > (\w+\.py) <<'PY'\n(.*?)^PY$",cmd(10),re.M|re.S))
assert len(files) == 2
rhythm = cmd(53).split("<<'PY'\n",1)[1].split('\nPY\n')[0]+'\n'
class Edit:
    def __init__(self,name):
        assert name in ('preprocess.py','/tmp/rhythm_impl.py')
        self.name = name
    def read_text(self):
        return rhythm if self.name.startswith('/') else files[self.name]
    def write_text(self,s):
        files[self.name] = s
# 22 is rolled back by 26 (restores step 16 copy of step 12).
# 72 is rolled back by 77 (restores step 72 copy of step 68).
for i in [12,26,31,41,45,53,62,68,77,85]:
    script = cmd(i).split("python3 - <<'PY'\n")[1].split('\nPY\n')[0]
    exec(script.replace('from pathlib import Path',''),dict(Path=Edit))
    if i==68:
        output = json.loads(d[70]['observation']['results'][0]['content'].split('Output:')[1])['output']
        assert ''.join(files['preprocess.py'].splitlines(True)[:250]) in output
        for name,data in files.items():
            assert re.search(r' '+str(len(data.encode()))+r' .* '+name+'$',output,re.M)
        print('step 70 transcript agrees, both file sizes and first 250 lines')
for name,data in files.items():
    print(name,len(data.encode()),hashlib.sha256(data.encode()).hexdigest())
    (a/'a-controls/r0_winner'/name).write_text(data)
