import sys,os,runpy
sys.path.insert(0,'/workspace')
sys.argv[0]='/workspace/bench.py'
mon=sys.monitoring
mon.use_tool_id(3,"replay")
seen=set()
def observe(code,offset):
    seen.add((code.co_filename,code.co_name))
    return mon.DISABLE
mon.register_callback(3,mon.events.PY_START,observe)
mon.set_events(3,mon.events.PY_START)
runpy.run_path(sys.argv[0],run_name='__main__')
for name in ('unit_cell','ode_functions_solver','water','rates'):
    if os.path.realpath(sys.modules[name].__file__)!='/workspace/'+name+'.py':
        raise RuntimeError('module origin')
for mod,name in [('unit_cell','_make_chunks'),('unit_cell','reconstruct'),('rates','mass_action_rates'),('water','source')]:
    if ('/workspace/'+mod+'.py',name) not in seen: raise RuntimeError(name)
if not callable(sys.modules['ode_functions_solver'].advance): raise RuntimeError('advance')
