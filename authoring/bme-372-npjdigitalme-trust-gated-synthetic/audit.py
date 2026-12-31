from pathlib import Path
import ast, hashlib, re, sys, tomllib
import numpy as np
here=Path(__file__).resolve().parent
task=here.parents[1]/'tasks'/here.name
sys.path.insert(0,str(task/'environment'))
import runner,gate
rng=np.random.default_rng(743)
legacy={'np':np}
for file,keys in [('scripts/tga_motor_manifold_diagnostic.py',['cov_shrink']),('tga/runner.py',['_logm_spd','_vec_upper','teacher_filter_agree_quantile'])]:
    tree=ast.parse((here/'upstream-repo'/file).read_text())
    tree.body=[node for node in tree.body if getattr(node,'name',None) in keys]
    exec(compile(tree,file,'exec',flags=__import__('__future__').annotations.compiler_flag),legacy)
x=rng.normal(size=(26,2,2,2,128))
x[0]=0
rows=np.array([legacy['_vec_upper'](legacy['_logm_spd'](legacy['cov_shrink'](e))) for e in x.reshape(-1,2,128)]).reshape(26,2,2,3)
err=np.max(abs(runner.features(x)-(rows[:,1]-rows[:,0]).reshape(26,6)))
assert err<1e-12
print('Upstream feature max diff',err)
class Adapter:
    def transform(self,x): return x
    def predict_proba(self,x): return np.column_stack((1-x,x))
legacy['covariance_features_logeuclid']=lambda X,eps: X[:,0,0]
for _ in range(50):
    p=rng.uniform(size=192)
    y=rng.integers(2,size=192)
    z=p[:,None,None]
    keep,lab=legacy['teacher_filter_agree_quantile'](z,y,Adapter(),Adapter(),.55,16)
    expected=[]
    for k in (4,8,16):
        pairs=[]
        for c in (0,1):
            a=keep[lab==c,0,0]
            indices=np.where(np.isin(p.astype(np.float32),a))[0]
            pairs.append(indices[np.argsort(-abs(p[indices]-.5))][:k])
        if min(map(len,pairs))==k: expected.append(np.stack(pairs,axis=1).ravel())
    actual=gate.eligible(p,y)
    assert len(expected)==len(actual) and all(np.array_equal(a,b) for a,b in zip(expected,actual))
print('50 agreement and quantile comparisons passed')
assert not gate.eligible(np.full(192,.5),np.arange(192)%2)
assert not gate.eligible(np.arange(20)/20,(np.arange(20)>10)*1)
print('Class collapse and post-quantile floor checks passed')
check=re.compile(r'\b(choi|yip|junho|daniel|andrew|cordelia|park|npj)\b|digital medicine|trust.?gated|10\.1038|10\.64898|doi:|arxiv|biorxiv|github|gitlab|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi.tuna|mirrors.tuna|tsinghua.edu|hf-mirror|aliyun',re.I)
for f in task.rglob('*'):
    assert not f.is_symlink()
    if f.is_file():
        assert not check.search(f.read_text()), f
assert tomllib.loads((task/'task.toml').read_text())['environment']['gpus']==0
print('Text, path, and CPU configuration checks passed')
files=sorted([f for f in (task/'environment').rglob('*') if f.is_file()]+[task/'task.toml',task/'instruction.md'])
with (here/'PUBLIC-HANDOFF.md').open('w') as f:
    print('# Blind handoff\n\nThe manifest covers every public file relative to the task root. The environment contains one interface fixture. No paper or repository identifiers, author names, host identities, internal paths, mirror addresses, binary payloads or symlinks were found in the task tree. Keep the private source record and original license with the distribution outside the solver workspace.\n\n## SHA-256\n\n```text',file=f)
    for file in files:
        print(hashlib.sha256(file.read_bytes()).hexdigest(), ' '+str(file.relative_to(task)),file=f)
    print('```',file=f)
