p='phantoms.py'
s=open(p).read()
s=s[:s.index('profiles =')] + '''profiles = [
    (1,1,.8,1,1,1,1,0,.5),
    (.8,1.6,.8,1,.9,1,1,0,.8),
    (1.17,.65,.95,.95,.8,1.14,1,0,.6),
    (.8,.9,.8,1.16,.8,1,1,0,.8),
    (.85,.8,.8,.93,1.6,.95,1,0,.8),
    (.9,.7,.8,.94,.7,1.23,1.12,1,.6),
    (.8,.8,.85,.96,1,1.04,1.45,2,.7),
    (.85,.8,1,1,1,1,1,3,1.38),
]
''' + s[s.index('H = W'):]
s=s.replace('    yield static','    yield static, static').replace('        yield frame.clip(0,1)','''        yield frame.clip(0,1), None''')
s=s.replace('def cine(', 'def anatomy(')
open(p,'w').write(s)
