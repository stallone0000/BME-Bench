"""Replay only source-writing parts of the trial in an empty directory."""
import json, pathlib, subprocess, sys
steps=json.load(open(sys.argv[1]))['steps']
for i in [9,10,12,17,18,22,27,32,36,38,54]:
    cmd=steps[i]['tool_calls'][0]['arguments']['input'].split(chr(96))[1].replace(r'\\',chr(92))
    cmd=cmd.split('\ng++')[0].split('\npython3 smoke.py')[0].split('\nPYTHONPATH=')[0]
    if i==27: cmd='\n'.join(cmd.splitlines()[2:])
    subprocess.run(['bash','-ec',cmd],cwd=sys.argv[2],check=True)
