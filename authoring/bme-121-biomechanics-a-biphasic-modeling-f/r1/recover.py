from pathlib import Path
import json,sys,tempfile,subprocess
dest=Path(__file__).resolve().parents[1]/'a-controls/r0_winner'
steps=json.load(open(sys.argv[1]+'/agent/trajectory.json'))['steps']
with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp)
    (root/'src/NewtonSolver').mkdir(parents=True)
    for i in [10,14,25,35,48,75,86,104,115,119,121]:
        x=steps[i]['tool_calls'][0]['arguments']['input'].split(chr(96))[1].replace(chr(92)*2,chr(92))
        if i in [10,14]:
            (root/x.split()[2]).write_text(x.split('\n',1)[1].split('\nEOF')[0]+'\n')
        else:
            body=x.split('\n',1)[1].split('\nPY\n')[0]
            subprocess.run(['python3','-c',body],cwd=root,check=True)
    for f,lines in [('fit.py',425),('src/NewtonSolver/NewtonSolver.cpp',174)]:
        p=root/f
        assert len(p.read_text().splitlines())==lines
        (dest/p.name).write_bytes(p.read_bytes())
