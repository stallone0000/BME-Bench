import os, sys, pickle, types, resource
resource.setrlimit(resource.RLIMIT_CORE,(0,0))
resource.setrlimit(resource.RLIMIT_FSIZE,(2**25,)*2)
resource.setrlimit(resource.RLIMIT_NPROC,(1,1))
import numpy as np
sys.path.insert(0,os.getcwd())
import panel, consistency, inheritance

mon=sys.monitoring
mon.use_tool_id(3,'coverage')
seen=set()
def mark(code, offset):
    seen.add(id(code))

mon.register_callback(3,mon.events.PY_START,mark)
required={}
for module,names in [(panel,['run']),(consistency,['eval_assignment','residuals','measure']),
        (inheritance,['marker_table','convert_state','powerset','create_transition_matrix','infer'])]:
    src=open(module.__name__+'.py','rb').read()
    codes={c.co_name:c for c in compile(src,module.__file__,'exec').co_consts if isinstance(c,types.CodeType)}
    for name in names:
        func=getattr(module,name)
        code=func.__code__
        if name not in ('measure','infer'):
            assert code==codes[name] and code.co_firstlineno==next(c.co_firstlineno for c in
                compile(src,module.__file__,'exec').co_consts if isinstance(c,types.CodeType) and c.co_name==name)
        required[module,name]=(func,code)
        mon.set_local_events(3,code,mon.events.PY_START)

with open('inputs','rb') as f, open('output','wb') as out:
    for i in range(864):
        p=pickle.load(f)
        for z in vars(p).values(): z.setflags(write=False)
        seen.clear()
        pred=panel.run(p)
        for (mod,name),(fn,code) in required.items():
            assert getattr(mod,name) is fn and fn.__code__ is code and id(code) in seen,name
        for z in pred: out.write(z.tobytes())
