from pathlib import Path
src = Path('/audit/variants.py').read_text()
i=src.index('configs=')
j=src.index('    modules.append')
src=src[:i]+'''configs = [(sz, pred, tail) for sz in (3,5,7) for pred in (4,5,6) for tail in (1,2)]
modules=[]
for sz,pred,tail in configs:
    m=types.ModuleType("sampling")
    steps={3:[.14,.36,.68],5:[.1,.2,.35,.58,.78],7:[.09,.18,.27,.42,.55,.7,.84]}[sz]
    end = {1:[.93,.84,.7,.48],2:[.84,.72,.55,.36]}[tail]
    exec(body.replace("1.004","1.0035").replace("state, 5)",f"state, {pred} if u < 2.6 else 4)").replace("mesh[:3] = [0.14, 0.36, 0.68]",f"mesh[:{sz}] = {steps}").replace("[0.93, 0.84, 0.7, 0.48]",str(end)),m.__dict__)
'''+src[j:]
exec(src)
