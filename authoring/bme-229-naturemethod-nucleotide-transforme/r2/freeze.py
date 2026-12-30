from adapt_paths import *
s=Path('../a-controls/dual.sh').read_text()
put('solution/solve.sh',s)
p=t/'tests/replay_worker.py'
s=p.read_text().replace('bias_t[1,:,j], history.bias[1,:,old]','bias_t[:,:,j], history.bias[:,:,old]').replace('Locked block 2','Locked')
p.write_text(s)
p=t/'environment/CONTRACT.md'
s=p.read_text().replace('bias[1,:,j] to history.bias[1,:,r]', 'bias[:,:,j] to history.bias[:,:,r] across both layers and all heads').replace('All first-block coefficients and any second-block coefficients outside these commitments','All coefficients outside these commitments')
p.write_text(s)
