import diffuse, concentrated, asymmetric

seed = 68712007
names = [a+'_'+b for a,b in zip(diffuse.names,concentrated.names)]

def generate(k, out):
    n = 12 + 2*(k % 3)
    boundary = 18 if k==10 else 12
    blocks = [(diffuse.generate,40-boundary-n),(asymmetric.generate,boundary),(concentrated.generate,n)]
    if k%2:
        blocks.reverse()
    for fn,count in blocks:
        fn(k,out,seed,count)
