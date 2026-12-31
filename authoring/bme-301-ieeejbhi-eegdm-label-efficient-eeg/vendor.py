import ast,sys
from pathlib import Path
src=Path("upstream-repo")
dest=Path(sys.argv[1])/"model"
def part(file,*intervals):
    lines=(src/(file+".py")).read_text().splitlines()
    return "\n".join(row for i,j in intervals for row in lines[i-1:j])+"\n"
def save(name,s):
    tree=ast.parse(s)
    for n in ast.walk(tree):
        if isinstance(n,(ast.Module,ast.ClassDef,ast.FunctionDef)):
            n.body=[b for b in n.body if not (isinstance(b,ast.Expr) and isinstance(b.value,ast.Constant) and isinstance(b.value.value,str))]
    (dest/(name+".py")).write_text(ast.unparse(tree)+"\n")
k='model/s4standalone'
s=part(k,(3,12),(14,25),(166,175),(185,206),(453,738),(754,766),(797,930),(977,1174))
s+='\nkernel_registry={"diag":SSMKernelDiag}\n'+part(k,(1678,1805))
s=s.replace("has_cuda_extension","False").replace("has_pykeops","False").replace("mode='dplr'","mode='diag'").replace("backend: str = 'cuda'","backend: str = 'naive'")
s=s[:s.index("        if False and C.dtype")]+"        log_vandermonde = log_vandermonde_naive\n"+s[s.index("        # Main kernel"):]
save('kernel',s)
save('diffusion_model',part("model/diffusion_model",(1,300)).replace('.s4standalone','.kernel').replace('kernel_init="diag"','kernel_init="diag-lin"'))
save('util',part('model/util',(1,3),(54,80))+part('src/util',(6,8),(12,18),(32,33)))
save('classifier',part('model/classifier',(1,105),(118,257)))
# Only the diagonal FFT path is supported. Drop unused dispatches to
# kernel implementations outside the selected source subset.
p=dest/'kernel.py'
s=p.read_text().splitlines()
replace={48:s[47].replace("'hippo'","'lin'"),77:'',78:'',79:'',
         87:'',88:'',89:'',90:'',91:s[90].replace('elif','if'),
         133:'        raise ValueError("Expected diagonal initialization")',
         139:"combinations = {'diag': ['diag-inv','diag-lin']}",
         409:'        if tie_dropout: raise ValueError("Unsupported dropout")\n        dropout_fn = nn.Dropout',
         431:'            raise ValueError("Full epochs only")'}
for i in range(134,138): replace[i]=''
assert "elif B_init" in s[90]
p.write_text('"""Diagonal kernels for full-epoch inference."""\n'+'\n'.join(replace.get(i,line) for i,line in enumerate(s,1))+'\n')
s=p.read_text().replace('contract = torch.einsum','log = logging.getLogger(__name__)\ncontract = torch.einsum')
p.write_text(s)
p=dest/'classifier.py'
s=p.read_text()
s=s[:s.index('        if False and is_caching')]+'''        query, start, end = self.query, self.start, self.end
'''+s[s.index('        x = input[0]'):]
p.write_text(s+'''
    # Downstream extension
    def fuse(self, tokens, maps, prototype):
        """Return a representation for the temporal decoder."""
        raise NotImplementedError
''')
