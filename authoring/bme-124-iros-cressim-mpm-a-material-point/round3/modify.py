from pathlib import Path
p=Path("generate.py")
s=p.read_text().replace("import numpy","import sys\nimport numpy").replace("*(.8+.12*r)","*(.8+.12*r)/5").replace(" x=y/sd"," phase=g.uniform(.02,.48,(T,1))\n x=((1-phase)*y+phase*np.vstack([np.zeros(84),y[:-1]]))/sd")
s=s.replace(" g=np.random.default_rng(571389+i)"," g=np.random.default_rng(613810+i)").replace(" c=program(T,0); r=program(36+4*i,1)",''' # Re-test the same transfer protocols under independent acquisitions.
 r=program(36+4*i,1)
 # Preload differences for each mechanical family, signs randomized.
 delta=np.array([3]*4+[.62]*2+[.8]*2+[.335]*2)*np.array([.014]*6+[.0035]*4)
 delta*=g.choice([-1.,1.],10)*(.76+.12*(i%5))
 g=np.random.default_rng(int(sys.argv[1])+i)
 gap=g.integers(3,8,2)
 c=program(T,0)''').replace("y=sim(c,p);","y=sim(c,p+delta);")
p.write_text(s)
