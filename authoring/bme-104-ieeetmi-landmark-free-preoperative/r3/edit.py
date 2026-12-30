from pathlib import Path
p=Path('tests/views.py')
s=p.read_text().replace("'occlusion']","'occlusion',\n       'pressure','dropout','reversal','combined']\nSEED = 385021")
s=s.replace('g=j//3','g=j//2').replace('385021+j','SEED+j')
s=s.replace('D=np.concatenate([interp(B,tri,w),*[interp(fn(6*m),tri,w)[:,:,None]*eye for fn in (np.sin,np.cos)],','''waves=[interp(fn(6*m),tri,w)[:,:,None]*eye for fn in (np.sin,np.cos)]
    # During retraction the wave columns are already spanned by visible modes.
    if B.shape[2]==16:
        assert np.allclose(interp(B[:,:,10:16],tri,w),.30*np.concatenate(waves,2))
        waves=[]
    D=np.concatenate([interp(B,tri,w),*waves,''')
s=s.replace('    B[:,:,16:]*=', '''    bed=np.clip((-m[:,0:1]-.42)*4,0,1)[:,None]
    wave=np.concatenate([fn(6*m)[:,:,None]*np.eye(3) for fn in (np.sin,np.cos)],2)
    B[:,:,10:16]=.30*wave+1.45*bed*B[:,:,10:16]
    B[:,:,16:]*=''').replace('B[:,:,16:]*=np.clip((-m[:,0:1]-.42)*4,0,1)[:,None]*1.55','B[:,:,16:]*=bed*1.55')
s=s.replace('for e in range(7):','phase=rand(-np.pi,np.pi,3)\n    for e in range(6):')
s=s.replace('        f=rand','''        if not early:
            if g==6: pressure=(-1.)**e
            if g==8: load=1.22*(-1.)**e*np.array([.8,-.6])
        f=rand''')
s=s.replace('6*m+rand(-np.pi,np.pi,3)','6*m+phase').replace('        h=a*h','''        phase+=2.1+.55*np.r_[load,pressure]+.6*w+.35*np.tanh(c[16:19])
        h=a*h''')
for i in [0,1,2,3,5]: s=s.replace('if g=='+str(i)+' else','if g in ('+str(i)+',9) else')
s=s.replace('>.1))','>(.49 if g==7 else .28)))').replace('222 if','242 if')
p.write_text(s)
p=Path('tests/grade.py')
s=p.read_text().replace('range(18)','range(20)').replace('j//3','j//2').replace('j%3','j%2').replace('3*i:3*i+3','2*i:2*i+2').replace('range(3)','range(2)').replace('25','31')
p.write_text(s)
p=Path('tests/worker.py')
p.write_text(p.read_text().replace('126','120').replace('i%7','i%6'))
