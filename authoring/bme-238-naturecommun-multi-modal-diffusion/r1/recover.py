"""Recover final sources from the seven editing calls, decoding JS template escapes."""
import json,sys,subprocess,pathlib
steps=json.load(open(sys.argv[1]))['steps']
dest=pathlib.Path(sys.argv[2])
for i in (9,10,12,22,24,33,35):
    js=steps[i]['tool_calls'][0]['arguments']['input']
    command=js.split(chr(96))[1].replace(r'\\',chr(92))
    delimiter='CPP' if i==10 else 'PY'
    command=command.split('\n'+delimiter+'\n')[0]
    if not command.endswith('\n'+delimiter): command+='\n'+delimiter
    subprocess.run(['bash','-ec',command],cwd=dest,check=True)
