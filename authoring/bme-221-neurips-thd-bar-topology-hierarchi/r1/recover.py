import os,json,pathlib as p
j=p.Path(os.environ['j'])
source=(p.Path(os.environ['t'])/'environment/model/norm_ms_quantizer.py').read_text()
for s in json.load(open(j/'agent/trajectory.json'))['steps']:
 for c in s.get("tool_calls",[]):
  x=c["arguments"]["input"]
  if "apply_patch" not in x:continue
  for h in x.split('*** End Patch')[0].split('@@\n')[1:]:
   before,after=(''.join(l[1:] for l in h.splitlines(True) if l[0] in chars) for chars in (' -',' +'))
   assert source.count(before)==1,repr(before)
   source=source.replace(before,after)
compile(source,'winner','exec')
p.Path('a-controls/r0_winner/norm_ms_quantizer.py').write_text(source)
