from pathlib import Path
from shutil import copyfile
import runpy
b=Path("b-controls/r2")
code=runpy.run_path(str(b/'run_tuned_controls_r2.py'))
def make(name,src,passes,sh):
    root=Path('a-controls')/name
    root.mkdir(exist_ok=True)
    call=f'''
    fn = lib.run_alt_pair_clean
    fn.argtypes = [ctypes.c_int]+[ctypes.c_void_p]*4+[ctypes.c_int]*2+[ctypes.c_double]*6+[ctypes.c_void_p]
    fn.restype = None
    fn(N, sig.ctypes.data, is_K.ctypes.data, is_M.ctypes.data, h_w.ctypes.data,
       384, {passes}, 34., 4200., 2800., {sh}, 13., 2.5, out.ctypes.data)
'''
    (root/'kernel.cpp').write_text(src)
    s='''#!/bin/bash
set -eu
cd /workspace/core
g++ -O3 -march=native -std=c++17 -fopenmp -shared -fPIC /solution/kernel.cpp -o tuned_controls_r2.so
sed -i '/^def pack(/q' fim.py
cat >>fim.py <<'PACK'
'''+code['PACK_IMPL']+'''PACK
sed -i '/^def compress(/q' modules.py
cat >>modules.py <<'COMPRESS'
'''+code['COMPRESS_TPL'].replace('{CALL}',call)+'''COMPRESS
'''
    (root/'solve.sh').write_text(s)
    (root/'solve.sh').chmod(0o755)
orig=(b/'ctrl6d_plain.cpp').read_text()
make("ctrl6e",orig,2,.85)
make("ctrl6g",(b/'ctrl6f_indep.cpp').read_text(),1,2.2)
# Adapt B's exact lane update to include the signed residual of all
# other lanes. Re-optimize six pairs in serial Gauss-Seidel order.
adapt=orig.replace('const double* partner_R,','const double* partner_R, const double* residual, double* projection,')
adapt=adapt.replace('step += w_pr * e * e;', 'e += residual[t]; step += w_pr * e * e / 12.;').replace('step += w_fu * e * e;', 'e += residual[t]; step += w_fu * e * e / 12.;')
adapt=adapt.replace('        cur_idx = nd.parent;', '''        if(has_dp[t]||has_dq[t]){
            const double* coeff=sig+((t+16)*LANES+l)*10+7;
            const double* state=has_dp[t]?nd.u:nd.v;
            projection[t]=coeff[0]*state[0]+coeff[1]*state[1]+coeff[2]*state[2];
        }
        cur_idx = nd.parent;''')
adapt=adapt[:adapt.index('    #pragma omp')] + '''    std::vector<double> total(N);
    std::vector<std::vector<double>> proj(LANES,std::vector<double>(N)), R=proj;
    for(int it=0;it<passes;it++){
        for(int l=0;l<LANES;l++){
            std::vector<int8_t> nib(N);
            std::vector<uint8_t> ref(N);
            for(int t=0;t<N;t++) total[t]-=proj[l][t];
            double price=it==0?1.:25.;
            solve_single_lane_clean(N,l,sig,is_K,is_M,h_w,
                it || l%2 ? R[l^1].data():nullptr,total.data(),proj[l].data(),W,
                w_sw,12.*price*w_pr,12.*price*w_fu,w_sh,w_mv,w_ho,nib,ref,R[l]);
            for(int t=0;t<N;t++){
                total[t]+=proj[l][t];
                nib_all[t*LANES+l]=nib[t];
                ref_all[t*LANES+l]=ref[t];
            }
        }
    }
    pack_archive(N, nib_all, ref_all, out_bytes);
}
}
'''
make('r3_alternating',adapt,2,2.2)
p=Path('a-controls/r3_alternating/solve.sh')
p.write_text(p.read_text().replace('34., 4200., 2800., 2.2, 13., 2.5','110., 4200., 2800., 2.2, 22., 5.'))
