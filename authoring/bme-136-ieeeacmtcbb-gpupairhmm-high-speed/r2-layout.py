from pathlib import Path
import hashlib,json
a=Path(__file__).resolve().parent
t=a.parents[1]/'tasks'/a.name
p=t/'tests/fixed_hashes.json'
d=json.loads(p.read_text())
def sha(b):return hashlib.sha256(b).hexdigest()
for f in d['fixed_files']:d['fixed_files'][f]=sha((t/'environment'/f).read_bytes())
for f,x in d['segmented_files'].items():
 b=(t/'environment'/f).read_bytes()
 ss=[]
 for m in x['markers']:
  l,r=m['begin'].encode(),m['end'].encode()
  i=b.index(l)+len(l)
  ss.append(b[:i])
  b=b[b.index(r,i):]
 ss.append(b)
 x['segment_lens']=list(map(len,ss))
 x['segment_hashes']=list(map(sha,ss))
p.write_text(json.dumps(d,indent=2)+'\n')
