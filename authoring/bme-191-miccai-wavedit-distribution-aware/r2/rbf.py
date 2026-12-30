from pathlib import Path
src = Path('/audit/variants.py').read_text()
i=src.index('configs=')
j=src.index('    modules.append')
src=src[:i]+'''configs = [(width,order) for width in (.4,.55,.7,1.) for order in (5,7)]
modules=[]
for width,order in configs:
    m=types.ModuleType("sampling")
    rbf = f"""
    if len(nodes) >= 2:
        n = np.array(nodes)
        def kernel(a):
            return np.exp(-0.5*((a[:,None] - n)/{width})**2)
        matrix = kernel(n) + 1e-10*np.eye(len(n))
        system = np.block([[matrix, np.ones((len(n),1))], [np.ones((1,len(n))), np.zeros((1,1))]])
        target = np.c_[kernel(pos), np.ones(len(pos))]
        basis = np.linalg.solve(system, target.T).T[:,:-1]
"""
    exec(body.replace("1.004","1.0035").replace("state, 5)",f"state, {order})").replace("    dt = OFFSET",rbf+"    dt = OFFSET"),m.__dict__)
'''+src[j:]
exec(src)
