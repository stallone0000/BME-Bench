"""Small private sensitivity experiment with the unmodified inference code."""
from pathlib import Path
import numpy as np
import agent, evaluate
from threadpoolctl import threadpool_limits
with threadpool_limits(1):
    for label, coeff in [('reference_first',.012),('balanced',.115),('refresh_first',1.3)]:
        text=Path('selection.py').read_text()
        assert text.count('.115')==3
        namespace={}
        exec(text.replace('.115',str(coeff)),namespace)
        agent.Selector=namespace['Selector']
        v=evaluate.root(np.mean([evaluate.case(i,[312001,i,3]) for i in range(8)],axis=0))
        print(label,*v.round(7),flush=True)
