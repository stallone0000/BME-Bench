from pathlib import Path
import sys
file=Path(sys.argv[1])
src=file.read_text()
src=src.replace('[.535,.475,.58,.935,1.18,1.19]',f'[.515,.475,{sys.argv[2]},.955,1.18,1.19]')
src=src.replace('[.5,.5,3.25,6.25,.5,.5]',f'[.65,.5,{sys.argv[3]},{sys.argv[4]},.5,2.5]')
src=src.replace('    def objective(u):','    power = 24\n    def objective(u):').replace('f**16','f**power').replace('16*f**15','power*f**(power-1)')
file.write_text(src)
