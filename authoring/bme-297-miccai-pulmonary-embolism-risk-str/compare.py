import json,sys
def readlog(path):
    return json.loads(next(x[7:] for x in open(path) if x.startswith('errors ')))
if __name__=='__main__':
    for j,(a,b) in enumerate(zip(*map(readlog,sys.argv[1:]))):
        print('%2d'%j,*('%7.4f'%x for x in a),' | ',*('%5.2f'%(y/x) for x,y in zip(a,b)))
