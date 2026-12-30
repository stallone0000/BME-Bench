from pathlib import Path
import ast, json, re, hashlib
a=Path(__file__).resolve().parents[1]
root=a.parents[1]
dest=a/'a-controls/r1_winner'
trial=root/'synth/harbor-jobs/bme-sol-bme-130-nature-human-de--r1-a1-1798580518/bme-130-nature-human-de-novo-mut__BH6qJ5N'
assert (trial/'verifier/reward.txt').read_text().strip()=='1.0'
session,=(trial/'agent/sessions').rglob('*.jsonl')
print(session.name,hashlib.sha256(session.read_bytes()).hexdigest())
sources={}
for line in session.read_text().splitlines():
    record=json.loads(line)['payload']
    call=record.get('input','')
    if 'cat >> consistency.py' in call:
        for name,body in re.findall("cat >> (\\w+.py) <<'PY'\\n(.*?)\\nPY\\n",call,re.S):
            src=(root/'easy-pool'/(a.name+'__round-1')/'environment'/name).read_text()
            assert '\\\\' not in body
            sources[name]=src.split('# EDIT BELOW\n')[0]+'# EDIT BELOW\n'+body+'\n'
            print(record['call_id'],name)
        for old,new in re.findall(r"\.replace\(('.*?'),('.*?')\)",call):
            sources['consistency.py']=sources['consistency.py'].replace(
                ast.literal_eval(old.replace('\\\\','\\')),ast.literal_eval(new.replace('\\\\','\\')))
    if 'wc -c consistency.py' in call:
        assert [len(sources[k]) for k in ('consistency.py','inheritance.py')]==[4377,14301]
        print('Both pre-comment byte counts verified')
    for patch in re.findall('\\*\\*\\* Begin Patch\n(.*?)\\*\\*\\* End Patch',call,re.S):
        header,*hunks=patch.split('@@\n')
        name=header.split()[-1]
        for h in hunks:
            old,new=[''.join(l[1:] for l in h.splitlines(keepends=True) if l[0] in (' ',sign)) for sign in '-+']
            assert sources[name].count(old)==1,(name,old)
            sources[name]=sources[name].replace(old,new)
        print(record['call_id'],name,len(hunks))
assert len(sources)==2
for name,s in sources.items():
    (dest/name).write_text(s)
    print(name,len(s.encode()),hashlib.sha256(s.encode()).hexdigest())
