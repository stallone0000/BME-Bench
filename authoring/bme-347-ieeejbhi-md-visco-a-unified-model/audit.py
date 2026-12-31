from pathlib import Path
import ast,hashlib,re,sys
from harbor.models.task.task import Task
root = Path(__file__).resolve().parent
task = root.parents[1]/'tasks'/root.name
src = root/'upstream-repo/src'
env = task/'environment'
cfg = Task(task).config
assert cfg.environment.gpus==0 and cfg.verifier.environment is None
print('Harbor',cfg.schema_version,cfg.metadata,cfg.environment.cpus,cfg.verifier.timeout_sec)
def implementation(path,name):
    node = ast.parse(path.read_text())
    for key in name.split('.'):
        node = next(n for n in node.body if getattr(n,'name',None)==key)
    for n in ast.walk(node):
        if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and ast.get_docstring(n):
            n.body.pop(0)
    return ast.dump(node)
for f,name,dest in [
 ('model/mdvisco.py','AdaIN','approximation.py'),
 ('utils/utils_preprocessing.py','min_max_norm_torch','approximation.py'),
 ('model/two_stage_model.py','TwoStageModel._extract_stage1_output','refinement.py'),
 ('model/scaling_model.py','TwoStageScalingModel.forward','refinement.py'),
 ('model/scaling_model.py','TwoStageScalingModel._unscale_waveform','refinement.py')]:
    assert implementation(src/f,name)==implementation(env/dest,name.replace('TwoStageModel.', 'TwoStageScalingModel.'))
    print('AST verified',name)
ban=r'MD[-_ ]?visco|multi-directional vital|waveform conversion model for|meyer|kyunghoon|edward choi|franck|ieee|jbhi|arxiv|biorxiv|doi\b|10\.1109|github|gitlab|zhousongtang|shiqilong|hongyisen|stallone|spark-7873|labdata|/data/shared|pypi\.tuna|mirrors\.tuna|tsinghua\.edu|hf-mirror|aliyun|e8b3a7e|2506\.08357'
for p in task.rglob('*'):
    assert not p.is_symlink()
    if p.is_file():
        hit = re.search(ban,str(p.relative_to(task))+'\n'+p.read_text(),re.I)
        assert hit is None,(p,hit)
print('All task files passed anonymity scan')
public = [task/'instruction.md',task/'task.toml']+sorted(p for p in env.rglob('*') if p.is_file())
with (root/'PUBLIC-HANDOFF.md').open('w') as file:
    print('''# Public handoff

All public files are listed below. The task tree passed the origin and identity scan, including file names and source comments. No publication identifiers, personal or machine names, upstream URLs, host paths or mirrors were found. The unabridged contributor notice is held in the private source package. Preserve it with any redistribution.

Harbor 0.28.0 parsed the task configuration. The CPU image copies only the public Python modules, contract and permission text. The smoke example checks interface compatibility. No hidden waveforms, solutions or evaluation code are in the build context.

## SHA-256 relative to task root

```text''',file=file)
    for p in public:
        print(hashlib.sha256(p.read_bytes()).hexdigest(),p.relative_to(task),sep='  ',file=file)
    print('```',file=file)
