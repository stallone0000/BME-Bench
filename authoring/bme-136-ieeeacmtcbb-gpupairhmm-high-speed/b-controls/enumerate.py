import math,struct,sys
seq='ACTN'
def paths(h,start=None):
    result={}
    def visit(i,j,s,p,c):
        for key in ([(s,i)] if j==len(h) else [])+(['end'] if i==4 and s!='d' else []):
            a,b=result.get(key,(0,0))
            result[key]=a+p,b+p*c
        if i<4 and j<len(h):
            emit=.9 if h[j]==seq[i] or seq[i]=='N' else .1/3
            visit(i+1,j+1,'m',p*emit*(.8 if s=='m' else .9),c)
        if i and i<4 and s!='d' and (not start or j):
            visit(i+1,j,'i',p*.1,c+(s=='i'))
        if i and j<len(h) and s!='i':
            visit(i,j+1,'d',p*.1,c+(s=='d'))
    if start:visit(start[1],0,start[0],1,0)
    else:
        for j in range(len(h)):visit(0,j,'d',1,0)
    return result
h='ACGACT'
open(sys.argv[1],'w').write('1 1\nACTN ++++ ++++ ++++ ++++\n'+h+'\n')
with open(sys.argv[2],'wb') as f:
    f.write(struct.pack('<i',2))
    for right,t in enumerate([h[:2],h[2:]]):
        d=paths(t)
        for s in 'mid':
            for i in range(1,129):
                v=paths(t,(s,i)).get('end',(0,0)) if right and i<4 else d.get((s,i),(0,0)) if not right else (0,0)
                f.write(struct.pack('<dd',*v))
        f.write(struct.pack('<dd',*d['end']))
    z,c=paths(h)['end']
    f.write(struct.pack('<dd',math.log10(z/6),c/z))
