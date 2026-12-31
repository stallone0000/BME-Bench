import ast
from pathlib import Path
import sys

source = Path(sys.argv[1]).read_text()
for node in ast.parse(source).body:
    name = {'synchronize':'frames','reconstruct':'gait'}[node.name]
    path = Path(name+'.py')
    path.write_text(path.read_text().split('def '+node.name+'(')[0]+ast.get_source_segment(source,node)+'\n')
