import ast,hashlib
from pathlib import Path
env=Path('environment')
def sha(b):
    return hashlib.sha256(b).hexdigest()
hashes={f:sha((env/f).read_bytes()) for f in ['worker.py','pipeline.py','layers.py']}
lock = '''
def stable(file, count, method):
    tree = ast.parse(Path(file).read_text())
    tree.body = tree.body[:count]
    if method == 'project':
        target = tree.body[-1].body[1]
    else:
        target = tree.body[-1]
    assert target.name == method and isinstance(target,ast.FunctionDef)
    target.body = []
    return hashlib.sha256(ast.dump(tree).encode()).hexdigest()

'''
exec(lock)
for f,method in [('EchoViewAggregator.py','project'),('processing.py','encode')]:
    n=len(ast.parse((env/f).read_text()).body)
    digest=stable(env/f,n,method)
    lock+=f"assert stable('{f}',{n},'{method}') == '{digest}'\n"
check = Path('tests/check.py')
s=check.read_text().replace('hashes = {}','hashes = '+repr(hashes)).replace('sys.path.insert',lock+'\nsys.path.insert').replace('import hashlib','import ast\nimport hashlib')
check.write_text(s)
