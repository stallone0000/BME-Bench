import ast
from check import d,a
source=a/'upstream-repo/PSG_MAE'
target=d/'environment/model'
def nodes(path,name):
    for node in ast.walk(ast.parse(path.read_text())):
        if getattr(node,'name',None)==name:
            node.decorator_list=[]
            yield node
for file,name in [('PSG_Encoder','Transformer_Block'),('PSG_Encoder','Conv1DBlock'),('PSG_Decoder','forward'),('losses','loss_recon_val'),('losses','sim_loss'),('masks','generate_masks')]:
    src=source/('data/PSG_dataset.py' if file=='masks' else 'model/'+file+'.py')
    ref=list(nodes(src,name))
    assert ref and list(map(ast.dump,ref))==list(map(ast.dump,nodes(target/(file+'.py'),name)))
    print(file,name,len(ref))
