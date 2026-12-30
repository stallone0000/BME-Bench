"""Reapply recorded edits to pristine starter Python files in this directory."""
import sys,glob,json,pathlib
for l in open(glob.glob(sys.argv[1]+'/agent/sessions/*/*/*/*')[0]):
 p=json.loads(l)['payload']
 if p.get('type') not in ('function_call','custom_tool_call'): continue
 s=p.get('arguments',p.get('input'))
 if 'cat > phase_inference.cpp' in s:
    pathlib.Path('phase_inference.cpp').write_text(s.split("<<'EOF'\n",1)[1].split('EOF`')[0])
 if 'tools.apply_patch' in s:
    patch=json.loads(s.split('apply_patch(',1)[1].strip()[:-2])
    f=pathlib.Path(patch.splitlines()[1].split('/')[-1])
    data=f.read_text()
    for hunk in patch.split('@@\n')[1:]:
        lines=hunk.split('*** End Patch')[0].splitlines(True)
        old=''.join(x[1:] for x in lines if not x.startswith('+'))
        new=''.join(x[1:] for x in lines if not x.startswith('-'))
        assert data.count(old)==1,old
        data=data.replace(old,new,1)
    f.write_text(data)
