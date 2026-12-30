from pathlib import Path
import ast, shutil,sys
dest=Path(sys.argv[1])/'models'
src=Path('upstream-repo')
shutil.copyfile(src/'LICENSE',dest/'LICENSE')
for name in ('encoder','decoder','latent_processor','conditioning','model'):
    text=(src/'models'/f'{name}.py').read_text().split('from __future__')[1]
    text='from __future__'+text
    if name=='model':
        text=text.split('    # Convenience:')[0].rstrip().rstrip('-# ').rstrip()+'\n'
    if name=='decoder':
        text=text[:text.index('    """',text.index('def fold_patches'))]+'    """Fold z-fastest patch tokens into x,y,z order."""\n    B, Np, P, _, _ = patch_voxels.shape\n    Gx, Gy, Gz = grid_shape\n'+text[text.index('    voxels = patch_voxels.view'):]
    text=text.replace('TFUSOperator','FieldModel').replace('TFUS','').replace('tFUSOperator','FieldModel')
    ast.parse(text)
    (dest/(name+'.py')).write_text(text.rstrip()+'\n')
(dest/'__init__.py').write_text('')
