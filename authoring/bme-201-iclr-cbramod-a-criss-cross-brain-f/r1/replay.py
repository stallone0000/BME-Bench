import json, pathlib,hashlib
a=pathlib.Path(__file__).resolve().parents[1]
root=a.parents[1]
archive=root/'easy-pool'/(a.name+'__round-0')/'environment'
dest=a/'a-controls/r0_winner'
trajectory=next(root.glob('synth/harbor-jobs/bme-sol-bme-201-iclr-cbramod-a-c-r0-a1-1798618365/*/agent/trajectory.json'))
src={f:(archive/f).read_text() for f in ['instrument.py','stripes.py']}
print(trajectory,hashlib.sha256(trajectory.read_bytes()).hexdigest())
for step in json.loads(trajectory.read_text())['steps']:
 for tc in step.get('tool_calls',[]):
    code=tc['arguments']['input']
    if step['step_id']==11:
        body=code.split("cat > reconstruction.py <<'PY'\n")[1].split("\nPY\n")[0]+"\n"
        assert '\\' not in body
        src['reconstruction.py']=body
    if 'tools.apply_patch(' not in code: continue
    print('patch',step['step_id'])
    for file in code.split('*** End Patch')[0].split('*** Update File: /workspace/')[1:]:
        name,*hunks=file.split('\n@@\n')
        offset=0
        for h in hunks:
            if not h.endswith("\n"): h+="\n"
            before=''.join(x[1:] for x in h.splitlines(True) if x[0] in ' -')
            after=''.join(x[1:] for x in h.splitlines(True) if x[0] in ' +')
            i=src[name].index(before,offset)
            src[name]=src[name][:i]+after+src[name][i+len(before):]
            offset=i+len(after)
for f,body in src.items():
 (dest/f).write_text(body)
 print(f,hashlib.sha256(body.encode()).hexdigest())
