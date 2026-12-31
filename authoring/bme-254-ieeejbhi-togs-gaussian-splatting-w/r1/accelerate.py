from pathlib import Path
a=Path(__file__).resolve().parents[1]
s=(a/'r1/v3/solve.sh').read_text()
s=s.replace('Truncate only the two coarse optimization passes.', 'Coarse-to-fine conic support, full tails in the final polish.')
s=s.replace('delta > .052 ? 13. : 25.', 'delta > .0505 ? 12. : (delta==.032 ? 16. : 25.)')
s=s.replace('    std::vector<double> T(F*M,1.), pred((F+1)*M), err(F*M), blur(F*M);','''    static thread_local std::vector<double> T, pred, err, blur;
    T.assign(F*M,1.);
    pred.resize((F+1)*M);
    std::fill_n(pred.begin(), M, 0.);
    err.resize(F*M);
    blur.resize(F*M);''')
s=s.replace('cache.push_back({i,j,w/(1-s),s*dw/(1-s),s*gx/(1-s),s*gy/(1-s)});','''double inv=1/(1-s), ratio=s*inv;
                cache.push_back({i,j,w*inv,ratio*dw,ratio*gx,ratio*gy});''')
s=s.replace("'-fno-math-errno'","'-ffast-math'")
s=s.replace('(.15,20),(.051,40),(.032,27),(.024,24)','(.15,18),(.051,36),(.032,24),(.024,21)')
(a.parents[1]/'tasks'/a.name/'solution/solve.sh').write_text(s)
