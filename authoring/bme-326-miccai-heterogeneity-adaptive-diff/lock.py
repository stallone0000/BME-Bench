import ast,hashlib,pathlib
h={}
for name,owner,fn in [('diffusion','Diffusion','correct_source'),('runner','MedicalRunner','predict'),('interface',None,None)]:
    t=ast.parse(open('environment/'+name+'.py').read())
    if fn:
        cls,=[n for n in t.body if isinstance(n,ast.ClassDef) and n.name==owner]
        method,=[n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name==fn]
        method.body=[ast.Pass()]
    h[name]=hashlib.sha256(ast.dump(t).encode()).hexdigest()
p=pathlib.Path('tests/verify.py')
p.write_text('\n'.join(('HASHES = '+repr(h)) if l.startswith('HASHES = ') else l for l in p.read_text().splitlines())+'\n')
