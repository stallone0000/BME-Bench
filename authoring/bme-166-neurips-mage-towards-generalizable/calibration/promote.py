from pathlib import Path
import sys
a=Path(__file__).resolve().parent
t=Path(sys.argv[1])
tests=t/'tests'
src=(a/'candidate/phantom.py').read_text().replace('from instrument import SCALES','from scipy.ndimage import convolve1d').replace('    from scipy.ndimage import convolve1d\n','').replace('        m = np.count_nonzero','        words = np.count_nonzero').replace('cursor + m*200//(4*(800//y.shape[2]))','cursor + words*y.shape[2]//16').replace('bad[...,:m]','bad[...,:words]').replace('reshape(*y.shape[:3],m)','reshape(*y.shape[:3],words)')
(tests/'phantom.py').write_text(src)
p=tests/'verify.py'
p.write_text(p.read_text().replace('210,100,81,565,54','98,47,38,265,25.5').replace('237,112,92,655,60','130,61,51,358,33').replace('1.35e-5','6.3e-6'))
p=t/'environment/CONTRACT.md'
s=p.read_text().replace('0.00001 and 0.00002','0.000005 and 0.000008').replace('0.0000135','0.0000063')
for x,y in zip(['210','100','081','565','054','237','112','092','655','060'],['098','047','038','265','0255','130','061','051','358','033']):
    s=s.replace('0.000'+x,'0.000'+y)
p.write_text(s)
