import sys,re
from pathlib import Path
n=int(sys.argv[1])
src=Path('revised/original.py').read_text().replace('400.0','25.0')
start=src.index('    P = basis(13)')
end=src.index('def measure')
body=re.sub(r'\b(11|13|18|22|24|28)\b',lambda m:str(int(m[1])+n-13),src[start:end])
Path(sys.argv[2]).write_text(src[:start]+body+src[end:])
