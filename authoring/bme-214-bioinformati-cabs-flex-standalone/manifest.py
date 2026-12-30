import json,hashlib,pathlib,sys
t=pathlib.Path(sys.argv[1])
manifest={}
for name in ['pipeline','utils','cmap','cluster','trajectory']:
    src=(t/'environment'/f'{name}.py').read_bytes()
    if name in ('cluster','trajectory'):
        src=src.partition(b'# EDIT BELOW\n')[0]+b'# EDIT BELOW\n'
    manifest[name+'.py']=[len(src),hashlib.sha256(src).hexdigest()]
(t/'tests'/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
