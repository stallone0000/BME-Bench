"""Replay the successful trial's two writes and eight edits, in an empty directory."""
import glob,json,subprocess,sys
from pathlib import Path
events = list(map(json.loads,open(glob.glob(sys.argv[1]+'/agent/sessions/*/*/*/*jsonl')[0])))
def body(index):
    raw=events[index]['payload']['input'].split(chr(96))[1]
    assert chr(92) not in raw and '${' not in raw
    return raw
for index,name in [(50,'discretize_grid.cpp'),(63,'motion.py')]:
    Path(name).write_text(body(index).split("<<'EOF'\n")[1].split('\nEOF')[0]+'\n')
def edit(cmd):
    subprocess.run(['sed','-i',cmd,'motion.py'],check=True)
edit(r's/np.arange(1, 4)\[None, :, None, None\]/np.arange(1, 4)[None, :, None, None, None]/')
edit(r'/    if len(case\["time"\]) == 1:/,+3d')
for i in [151,212,282,307,351]:
    for patch in events[i]['payload']['input'].split(chr(96))[1::2]:
        assert chr(92) not in patch
        subprocess.run(['apply_patch'],input=patch+'\n',text=True,check=True)
edit(r's/count = blocks\[0\]\.shape\[0\]/count = blocks[0][1].shape[0]/')
for file,size in [('motion.py',29505),('discretize_grid.cpp',3108)]:
    assert Path(file).stat().st_size == size
