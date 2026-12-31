from pathlib import Path
import ast,subprocess
a=Path.cwd()
up=(a/'upstream-repo').resolve()
public=a.parents[1]/'tasks'/a.name/'environment'
print(subprocess.check_output(['git','-c','safe.directory='+str(up),'-C',str(up),'rev-parse','HEAD'],text=True).strip())
for path,names in [('model/standard_1020_chorder.py',['standard_1020','ms_ch_lst','ms_ch_dict','flatten_from_dimension','cat_lst_to_2dim','list_dimension','ch_nums']),('model/norm_ms_quantizer.py',['Phi','group_chans_by_mean','expand_chans_by_copy'])]:
 def nodes(base):
    out={}
    for x in ast.walk(ast.parse((base/path).read_text())):
        if isinstance(x,ast.Assign) and isinstance(x.targets[0],ast.Name):
            out[x.targets[0].id]=ast.dump(x)
        if isinstance(x,(ast.ClassDef,ast.FunctionDef)):
            out[x.name]=ast.dump(x)
    return out
 x,y=nodes(up),nodes(public)
 for key in names:
    print(path,key,'equal' if x[key]==y[key] else 'edited')
    assert x[key]==y[key]
