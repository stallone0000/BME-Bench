from pathlib import Path
import sys
import cProfile,pstats
home=Path(__file__).resolve().parent
task=home.parents[1]/'tasks'/home.name
sys.path[:0]=[str(task/'environment'),str(task/'tests')]
from phantom import scan
import relaxation_parameters as rp
code=(home/'fast.sh').read_text().split("<<'PY'\n")[1].rsplit('\nPY',1)[0]
exec(code.replace('from threadpoolctl import threadpool_limits','').replace('threadpool_limits(limits=1, user_api="blas")',''),rp.__dict__)
args,target=scan(rp.spectral_bank,435619,3,0)
prof=cProfile.Profile()
prof.enable()
for k in range(7):
 rp.reconstruct(*args)
prof.disable();print(rp.reconstruct(*args)[:2])
pstats.Stats(prof).sort_stats('tottime').print_stats(13)
