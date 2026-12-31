from pathlib import Path
p=Path('../../tasks')/Path.cwd().name/'tests/phantom.py'
s=p.read_text().replace('return (bg+fg).reshape(2,-1).T, fg.sum(axis=0).ravel() > .17','return (bg+fg).reshape(2,-1).T').replace('truth, dense = mixture(rng,style)','''truth = mixture(rng,style)
    while not ((truth.max(1)<.2).any() and ((truth.max(1)>.32)&(truth.min(1)<.16)).any()):
        truth = mixture(rng,style)''').replace('truth,dense,probe,check','truth,probe,check').replace('    diff = estimate - truth','''    diff = estimate - truth
    quiet = truth.max(1)<.2
    active = truth>.32
    cross = (truth<.16) & active[:,::-1]''').replace('diff[~dense],diff[dense],detail','diff[quiet],diff[active],diff[cross],detail')
p.write_text(s)
