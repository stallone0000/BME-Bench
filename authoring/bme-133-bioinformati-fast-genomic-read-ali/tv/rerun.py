import json,pathlib,subprocess,sys,shutil,time
for k in sys.argv[1:]:
    old=pathlib.Path('verified')/k
    while not (old/'log').exists() or 'real\t' not in (old/'log').read_text():time.sleep(2)
    result=json.loads((old/'results.json').read_text())
    if any(c.get('limit')==.00224 for c in result['cases']):
        shutil.copytree(old,pathlib.Path('locked')/k)
    else:
        subprocess.run(['./locked.sh',k,k],check=True)
