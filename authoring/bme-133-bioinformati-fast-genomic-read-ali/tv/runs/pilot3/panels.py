import diffuse, concentrated

seed = 517776
names = [a+'_'+b for a,b in zip(diffuse.names,concentrated.names)]

def generate(k, out):
    n = 10 + k % 5
    blocks = [(diffuse.generate,20-n),(concentrated.generate,n)]
    if k%2:
        blocks.reverse()
    for fn,count in blocks:
        fn(k,out,seed,count)
