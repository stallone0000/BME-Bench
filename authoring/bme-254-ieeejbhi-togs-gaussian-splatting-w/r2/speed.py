from pathlib import Path
a=Path(__file__).resolve().parents[1]
p=a.parents[1]/'tasks'/a.name/'solution/solve.sh'
s=p.read_text()
s=s.replace('delta > .0505 ? 12. : (delta==.032 ? 16. : 25.)','delta > .0505 ? 10. : (delta==.032 ? 14. : 25.)')
s=s.replace('(.15,23),(.051,42),(.032,28),(.024,25)','(.15,16),(.051,32),(.032,22),(.024,16)')
s=s.replace('        for(int j=0;j<M;++j) {\n            int bank=(j/H)%2','''        for(int v=0;v<H;++v) for(int u=0;u<H;++u) {
            int j=v*H+u;
            int bank=v%2''').replace('H-1-j%H : j%H','H-1-u : u').replace('(j%H)*(G-1.)','u*(G-1.)').replace('(j/H)*(G-1.)','v*(G-1.)')
s=s.replace('double opacity, radius, dx,dy, scale,roll;', 'float opacity, radius, dx,dy, scale,roll;')
s=s.replace('w*inv,ratio*dw,ratio*gx,ratio*gy,','float(w*inv),float(ratio*dw),float(ratio*gx),float(ratio*gy),').replace('ratio*invm*(m*dil-n*spin),ratio*invm*(n*dil+m*spin)', 'float(ratio*invm*(m*dil-n*spin)),float(ratio*invm*(n*dil+m*spin))')
s=s.replace('    std::vector<double> dI(M);','    static thread_local std::vector<double> dI;\n    dI.resize(M);')
p.write_text(s)
