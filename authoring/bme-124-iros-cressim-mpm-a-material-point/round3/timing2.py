from pathlib import Path
import sys
t=Path(sys.argv[1])
s=Path('identify.cpp').read_text().replace('Info build(const Record& data,const Eigen',Path('polish.inc').read_text()+'\nInfo build(const Record& data,Eigen').replace('    int shift[]','    if(iter==3 || iter==5) resync(data,base,x);\n    int shift[]').replace('    return decode(x.head<10>());','''    auto p=decode(x.head<10>());
    resync(data,simulate(data.calibration,p),x);
    data.phase.assign(x.data()+10,x.data()+n);
    return p;''')
(t/'solution/identify.cpp').write_text(s)
s=Path('regression/grade.py').read_text().replace('def fields(x):','def fields(x,phase):').replace('    return [y[:,[0,1,2,6,7,8]],y[:,[3,4,5,9,10,11]]','''    lag=np.resize(phase,len(y))[:,None]
    loads=y[:,:12]
    z=(1-lag)*loads+lag*np.vstack([np.zeros(12),loads[:-1]])
    return [z[:,[0,1,2,6,7,8]],z[:,[3,4,5,9,10,11]]''').replace("            require(p.size", """            phase=p[10:]
            p=p[:10]
            require(len(phase)==len(d['phase']) and (.02<=phase).all() and (phase<=.48).all(),'clock')
            require(p.size""").replace("fields(x),fields(np.array(d['truth']))","fields(x,phase),fields(np.array(d['truth']),d['phase'])")
Path('clock/grade.py').write_text(s)
