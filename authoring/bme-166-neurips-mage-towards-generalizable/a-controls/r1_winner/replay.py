"""Reproduce the traced edits from the original trial in a scratch copy of the starter."""
import json, pathlib, shlex, subprocess, sys
p = pathlib.Path
items = {}
for line in (p(sys.argv[1])/'agent/codex.txt').open():
    if 'command_execution' in line and 'item.completed' in line:
        d = json.loads(line)['item']
        items[int(d['id'][5:])] = d

for n in (15,20,30,39,50,52,59,61,67,69,86,94,103):
    d = items[n]
    command = shlex.split(d['command'])[2]
    if n == 67:
        assert d['aggregated_output'] == ''.join(p('eeg_receiver.py').read_text().splitlines(True)[:460] + p('backbone.py').read_text().splitlines(True)[-12:])
        continue
    if n == 15:
        command = command.split('/usr/bin/time')[0]
    elif n in (20,94):
        command = command.splitlines()[0]
    else:
        script = command.split("python3 - <<'PY'\n")[1].split('\nPY\n')[0]
        script = script.split("p=Path('/tmp/eeg_sim.py')")[0]
        command = "python3 - <<'PY'\n" + script + "\nPY\n"
    command = command.replace('/workspace/eeg_receiver.py','eeg_receiver.py').replace('/tmp/eeg_receiver.py','scratch.py')
    subprocess.run(['bash','-ec',command],check=True)
p('scratch.py').unlink()
