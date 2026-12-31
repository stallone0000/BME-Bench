from pathlib import Path
import hashlib
import ast

def digest(data):
    return hashlib.sha256(data).hexdigest()

with open('tests/frozen','w') as f:
    for name in ['fusion.py','branches.py','engine.py','memory.py']:
        data=Path('environment',name).read_bytes()
        prefix,mark,_=data.partition(b'    # Extension\n')
        method='-'
        shape='-'
        if mark:
            tree=ast.parse(data)
            node=tree.body[-1].body[-1]
            method=digest(ast.dump(node).encode())
            node.body=[]
            shape=digest(ast.dump(tree).encode())
        print(name,digest(prefix+mark),shape,method,file=f)
