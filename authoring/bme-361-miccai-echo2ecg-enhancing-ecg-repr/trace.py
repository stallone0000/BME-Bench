from pathlib import Path
import ast
root=Path(__file__).resolve().parent
snapshot=root/'upstream-repo'
workspace=root.parents[1]/'tasks'/root.name/'environment'
def find(file,selector):
    tree=ast.parse(file.read_text())
    for name in selector.split('.'):
        tree=next(n for n in tree.body if getattr(n,'name',None)==name)
    if ast.get_docstring(tree) is not None:
        tree.body.pop(0)
    return ast.dump(tree)
for src,dst,selector in [
    ('ecg/data_processing/processing.py','processing.py','Normalisation'),
    ('shared/models/token_aggregation/Pooling.py','layers.py','AttentionPooling'),
    ('multimodal/losses/CLIPLoss.py','layers.py','CLIPLoss'),
    ('echo/models/EchoViewAggregator.py','EchoViewAggregator.py','EchoViewAggregator.forward')
]:
    assert find(snapshot/src,selector)==find(workspace/dst,selector)
    print('same executable syntax',selector,src,dst)
