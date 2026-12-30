import json,shlex,sys,pathlib
root = pathlib.Path(sys.argv[1])/'agent'
dest=pathlib.Path('a-controls/r1_winner')
for line in (root/'codex.txt').read_text().splitlines():
 x=json.loads(line).get('item',{})
 if x.get('exit_code')==0 and x['id'] in ('item_8','item_11'):
  cmd=shlex.split(x['command'])[2]
  file=dest/pathlib.Path(cmd.split()[2]).name
  file.write_text(cmd.split('\n',1)[1].split('\nPY\n',1)[0]+'\n')
count=0
for line in next((root/'sessions').rglob('*.jsonl')).read_text().splitlines():
 if '*** Begin Patch' not in line:continue
 patch=json.loads(line)['payload']['input'].split(chr(96))[1]
 assert '\\' not in patch and '$' not in patch
 header,*hunks=patch.split('*** End Patch')[0].split('\n@@')
 path=dest/pathlib.Path(header.split(': ')[1]).name
 src=path.read_text().splitlines()
 pos=0
 for h in hunks:
  context,*diff=h.rstrip('\n').split('\n')
  if context.strip():pos=next(i for i in range(pos,len(src)) if src[i].strip()==context.strip())+1
  before=[s[1:] for s in diff if not s.startswith('+')]
  after=[s[1:] for s in diff if not s.startswith('-')]
  pos=next(i for i in range(pos,len(src)+1) if src[i:i+len(before)]==before)
  src[pos:pos+len(before)]=after
  pos+=len(after)
 path.write_text('\n'.join(src)+'\n')
 count+=1
assert count==7
