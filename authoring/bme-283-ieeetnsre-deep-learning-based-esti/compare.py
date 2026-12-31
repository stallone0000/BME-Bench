import json,sys
def read(name):
    return json.loads(next(s for s in open(name+'.log') if s.startswith('{"metrics"')))
def combo(first,second):
    a=read(first)['metrics']
    b=read(second)['metrics']
    v=[[(x+y)/2 for x,y in zip(i,j)] for i,j in zip(a,b)]
    for k,row in enumerate(v):
        print(k, *['%.4f'%x for x in row])
    print('avg', *['%.4f'%(sum(u)/12) for u in zip(*v)])
    print('max', *['%.4f'%max(u) for u in zip(*v)])
if __name__=='__main__':
    combo('dev0','extra1')
    combo('unseen1','extra2')
