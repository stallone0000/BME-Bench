from pathlib import Path
import json,sys,subprocess
rollout = next(Path(sys.argv[1]).rglob('rollout*'))
for j,line in enumerate(rollout.open()):
    if j in (54,88,97,137,152,168,188,226,234,252,268,285,294,322,331):
        cmd=json.loads(line)['payload']['input'].split('`')[1].replace('\\\\','\\')
        cmd=cmd.split('PYTHONPATH=')[0].split('python3 smoke.py')[0]
        cmd=cmd.replace('/tmp/','./')
        subprocess.run(['bash','-ec',cmd],check=True)
