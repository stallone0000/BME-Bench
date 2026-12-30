import diffuse, concentrated, asymmetric

seed = 927413
names = [a+'_'+b for a,b in zip(diffuse.names,concentrated.names)]

def generate(k, out):
    n = 6 + k % 3
    blocks = [(diffuse.generate,14-n),(asymmetric.generate,6),(concentrated.generate,n)]
    if k%2:
        blocks.reverse()
    for fn,count in blocks:
        fn(k,out,seed,count)
