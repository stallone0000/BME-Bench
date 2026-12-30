"""Replay only the file edits from the archived successful trial, using JS cooked strings."""
import json,sys,glob,subprocess,re
for i,x in enumerate(map(json.loads,open(glob.glob(sys.argv[1]+'/agent/sessions/*/*/*/*jsonl')[0]))):
    if i in (43,54,161,170,195,233,284,301,343,365,386):
        raw=x['payload']['input'].split('`')[1]
        assert not re.search(r'\\[^\\n]',raw.replace('\\\\','')),i
        s=raw.replace('\\\\','\x00').replace('\\n','\n').replace('\x00','\\')
        if i in (43,386):
            subprocess.run(['apply_patch'],input=s,text=True,check=True)
        elif i==54:
            open('motion.py','w').write(s.split("<<'PY'\n")[1].split('\nPY\n')[0]+'\n')
        else:
            transform=s.split("<<'PY'\n")[1].split("open(p,'w').write(s)")[0]
            assert "p='motion.py'" in transform
            exec(transform+"open(p,'w').write(s)",{'__builtins__':{'open':lambda name,*args:open('motion.py',*args) if name=='motion.py' else None}})
    if i in (425,426,430,431): print(str(x['payload'].get('output'))[:800])
