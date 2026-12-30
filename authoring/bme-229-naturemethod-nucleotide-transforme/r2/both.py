from adapt_paths import *
s=(t/'solution/solve.sh').read_text().replace('stored = torch.zeros(3,n','stored = torch.zeros(2,3,n').replace('stored[:,h.ids] = h.bias[1]','stored[:,:,h.ids] = h.bias').replace('fixed[1] = frozen[ids]','fixed[:] = frozen[ids]').replace('initial[1] = torch.where(fixed[1],stored[:,ids],initial[1])','initial = torch.where(fixed,stored[:,:,ids],initial)')
s=s.replace('(0,1,1,4)','(0,1,1,4)').replace('if r.abs().max() < 1.e-9:', 'if r.abs().max() < 1.e-8:')
Path('../a-controls/dual.sh').write_text(s)
p=Path('dualtest/replay_worker.py')
p.write_text(Path('monitor/replay_worker.py').read_text().replace('bias_t[1,:,j], history.bias[1,:,old]','bias_t[:,:,j], history.bias[:,:,old]').replace('Locked block 2','Locked'))
