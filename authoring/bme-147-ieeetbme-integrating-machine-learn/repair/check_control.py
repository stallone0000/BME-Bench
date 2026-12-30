from pathlib import Path
import ast, re
a=Path(__file__).resolve().parents[1]
source=ast.parse((a/'b-controls/run_controls.py').read_text())
parts={n.targets[0].id:ast.literal_eval(n.value) for n in source.body if isinstance(n,ast.Assign) and isinstance(n.value, ast.Constant)}
for script,names in [('04_strong_competent_baseline.sh', ['CONTROL4_GAIT_EVENTS','FIXED_FOOT_OPT','FIXED_COP_PREDICTOR','CONTROL4_HYBRID_TRACKER','FIXED_JOINT_LOADING']),('02_standalone_bypass.sh',['CONTROL2_PIPELINE'])]:
    patches=re.findall(r"^cat > (\S+) <<'PY'\n(.*?)^PY$", (a/'a-controls'/script).read_text(), re.S|re.M)
    assert len(patches)==len(names)
    for (path,data),name in zip(patches,names):
        assert data.strip()==parts[name].strip(),(path,name)
        print(script,path,'matches',name)
