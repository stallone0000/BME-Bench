from pathlib import Path
import sys
exec(Path(__file__).with_name('testfront.py').read_text().split('for seed in map')[0])
data=workload.generate_quality_dataset(918)
u=data['u_all']
x=np.empty_like(u)
for i in ('q1','q2'): x[data[i+'_idx']]=data[i+'_x']
from scipy.signal import firwin
row=142
for width in (35,45,55,65,77):
 for freq in (53,54,55,56,57,58,59):
    code=Path(__file__).with_name('testfront.py').read_text().split('exec(')[1].split('for seed')[0]
    orig=codec
    codec=orig.replace("45, 57,",f"{width}, {freq},")
    exec(eval('('+code))
    z=clean(x[row:row+1])
    print(width,freq,np.abs(z-u[row]).max(),np.linalg.norm(np.convolve(z[0],firwin(55,55,pass_zero=False,fs=128),'same')[20:-20]))
