import ast
from pathlib import Path
a=Path(__file__).resolve().parent
r=a/'upstream-repo/src/genesis'
t=a.parents[1]/'tasks'/a.name/'environment'
def compare(p,q,name,cls=None):
    def lookup(path, parent):
        block=ast.parse(path.read_text()).body
        if parent:
            block=next(x for x in block if getattr(x,'name',None)==parent).body
        fn=next(x for x in block if getattr(x,'name',None)==name)
        return ast.dump(ast.Module(body=fn.body, type_ignores=[]))
    assert lookup(r/p,cls[0] if cls else None)==lookup(t/q,cls[1] if cls else None)
    print(name,'body AST identical')
compare('models/gnn/vn_g.py','vn_g.py','forward',('VN_Gv2_MessagePassing','Fusion'))
compare('data/utils/networkx.py','vn_g.py','networkx_line_graph')
compare('data/utils/networkx.py','scores.py','networkx_find_root')
for fn in ['qanadli','_is_terminal','_count_terminal_descendants','mastora']:
    compare('analysis/scores/'+('mastora' if fn=='mastora' else 'qanadli')+'.py','scores.py',fn)
