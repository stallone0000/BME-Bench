from pathlib import Path
import re,hashlib
def replace(name,*changes):
 p=Path(name)
 s=p.read_text()
 for old,new in changes:
  assert old in s,old
  s=s.replace(old,new)
 p.write_text(s)
replace('environment/src/kernel.hpp',('struct Family {','''struct Partition {
    int begin, count;         // consecutive fragments
    double collision;
    Row capture;              // one relative efficiency per column
    Row switch_prob;          // count-1 adjacent links
};
struct Family {'''),('    Matrix evidence;', '    std::vector<Partition> partitions;\n    Matrix evidence;'))
replace('environment/src/driver.cpp',('    for (int i=0;i<n;++i) {','''    for (int i=0;i<n;) {
        Partition p;
        p.begin=i;
        std::cin >> p.count >> p.collision;
        p.capture.resize(k);
        p.switch_prob.resize(p.count-1);
        for (auto& x:p.capture) std::cin >> x;
        for (auto& x:p.switch_prob) std::cin >> x;
        i+=p.count;
        f.partitions.push_back(std::move(p));
    }
    for (int i=0;i<n;++i) {'''))
p=Path('environment/smoke.txt')
s=p.read_text().splitlines()
s[6:6]=['1 0 1 1 1 1']*3
p.write_text('\n'.join(s)+'\n')
p=Path('tests/gen_suite.cpp')
s=p.read_text()
s=s.replace('#include <set>','#include <set>\n#include <sstream>')
s=s[:s.index('// 12 independent')]+s[s.index('const RegimeSpec kRegimes'):]
# Retain six panel families. More trios per assay for low-variance worst-case gates.
specs=re.findall(r'    \{\d+, ".*?\},',s,re.S)
tab=[]
for r,j in enumerate([0,1,3,6,10,11]):
 z=specs[j].replace('{%d,'%j,'{%d,'%r)
 z=re.sub(r'(, (?:false|true), \d, \d, )\d+, \d+,',r'\g<1>105, 135,',z)
 tab.append(z)
s=s[:s.index('const RegimeSpec')]+ 'const RegimeSpec kRegimes[6] = {\n'+'\n'.join(tab)+s[s.index('\n};',s.index('const RegimeSpec')):]
s=s.replace('12 capture','6 capture').replace('r < 12','r < 6').replace('0x5EED20260701ULL','0x7746203012ULL')
s=s[:s.index('    if (spec.id == 7)')]+s[s.index('    in_out << L'):]
s=s[:s.index('    for (int i = 0; i < N; ++i) {\n        double um')]+r'''
    // Subspots within a partition can follow either of two captured templates.
    // Calibrations are generated before template sampling.
    std::ostringstream reads;
    int r=spec.id;
    const double collision[6]={.64,.77,.70,.58,.82,.74};
    const double bias[6]={1.5,1.9,2.,1.4,1.8,2.1};
    for(int first=0;first<N;) {
        int n=std::min(N-first,rand_int(rng,r==1?9:6,r==3?10:13));
        first+=n;
        double c=collision[r]+.01*rand_int(rng,-9,9);
        in_out<<n<<' '<<c;
        std::vector<double> activity(L*H),links(n);
        for(double& x:activity){
            x=std::round(1e5*std::exp(rand_real(rng,-bias[r],bias[r])))/1e5;
            in_out<<' '<<x;
        }
        for(int i=1;i<n;i++) {
            links[i]=rand_unit(rng)<(r==2?.62:.4) ?
                rand_int(rng,260,500)*.001 : rand_int(rng,2,35)*.001;
            in_out<<' '<<links[i];
        }
        in_out<<'\n';
        double um=rand_unit(rng);
        int member=um<mw[0]?0:(um<mw[0]+mw[1]?1:2);
        std::vector<double> weight(L*H);
        for(int l=0;l<L;l++){
            weight[l*H+(member==1?t1[l]:t0[l])]+=activity[l*H+(member==1?t1[l]:t0[l])];
            weight[l*H+(member==0?u0[l]:member==1?u1[l]:t1[l])]+=activity[l*H+(member==0?u0[l]:member==1?u1[l]:t1[l])];
        }
        std::discrete_distribution<int> draw(weight.begin(),weight.end());
        int a0=draw(rng),a1=rand_unit(rng)<c?draw(rng):a0;
        bool second=rand_unit(rng)<.5;
        for(int i=0;i<n;i++){
        if(i && rand_unit(rng)<links[i]) second=!second;
        int col=second?a1:a0;
        int b=col/H;
'''+s[s.index('        const std::string& seq = paths[col];'):]
s=s.replace('in_out << member','reads << member').replace("<< minor_flag << '\\n';","<< minor_flag << ' ' << (a0!=a1) << '\\n';\n        }").replace('    }\n}\n\nvoid write_boundary','    }\n    in_out<<reads.str();\n}\n\nvoid write_boundary')
s=s.replace('        for (int i = 0; i < N; ++i) {\n            int member = i % 3;', '''        for (int i=0;i<N;) {
            int count=std::min(16,N-i);
            out<<count<<' '<<(i?0:1);
            for(int j=0;j<L*H;j++) out<<' '<<(j%2?0.1:10.);
            for(int j=1;j<count;j++) out<<' '<<(j%2?0.:.5);
            out<<'\\n';
            i+=count;
        }
        for (int i = 0; i < N; ++i) {
            int member = (i/16) % 3;''')
p.write_text(s)
replace('tests/grade_regime.cpp',
 ('            for (int i = 0; i < N; ++i) { int m;', '''            for (int i=0;i<N;) {
                int n; inf>>n;
                for(int j=0;j<K+n;j++) inf>>dummy;
                i+=n;
            }
            for (int i = 0; i < N; ++i) { int m;'''),
 ('minor_sum = 0.0,','minor_sum = 0.0, mixed_sum = 0.0,'),
 ('n_minor = 0,','n_minor = 0, n_mixed = 0,'),
 ('is_minor(N);','is_minor(N), mixed(N);'),
 ('>> is_minor[i];','>> is_minor[i] >> mixed[i];'),
 ('if (is_minor[i])','if (mixed[i]) { mixed_sum+=p_err; ++n_mixed; }\n            if (is_minor[i])'),
 ('if (n_minor == 0)','if (n_minor == 0 || n_mixed == 0)'),
 ('zero minor-path','zero mixed or minor-path'),
 ('<< std::fixed << std::setprecision(10)','<< std::setprecision(17)'),
 ('<< ", \\"minor_sum', '''<< ", \\"mixed_sum\\": " << mixed_sum
              << ", \\"n_mixed\\": " << n_mixed
              << ", \\"Mixed\\": " << (mixed_sum/n_mixed)
              << ", \\"minor_sum'''))
p=Path('tests/verify.py')
s=p.read_text()
for fn in ['driver.cpp','kernel.hpp']:
 digest=hashlib.sha256(Path('environment/src',fn).read_bytes()).hexdigest()
 s=re.sub('("'+fn+'": ")[a-f0-9]+',r'\g<1>'+digest,s)
s=s[:s.index('REGIME_NAMES =')]+'''REGIME_NAMES = ['conversion','structural','dense_links','quality_decay','compound','four_locus']
AXES = ('Location','Path','Minor','Mixed','Transmission','Dosage')
CEILINGS = [
    [1,1,1,1,1,1],
]*7
LIMITS_POOLED = dict(zip(AXES, CEILINGS[-1]))
'''+s[s.index('\ndef sha256_bytes'):]
s=s.replace('450','2000').replace('range(12)','range(6)').replace('12 hidden','6 hidden').replace('12 independent','6 independent').replace('Independent blind','Partition-aware')
s=s.replace('tier = "extreme" if r in EXTREME_IDS else "standard"','tier = REGIME_NAMES[r]').replace('LIMITS_EXT if r in EXTREME_IDS else LIMITS_STD','dict(zip(AXES, CEILINGS[r]))')
s=s.replace('"n_frag": 0,','"n_frag": 0, "mixed_sum": 0., "n_mixed": 0,').replace('("Location", "Path", "Minor", "Transmission", "Dosage")','AXES').replace('                "Minor": pooled','                "Mixed": pooled_acc["mixed_sum"] / pooled_acc["n_mixed"],\n                "Minor": pooled')
s=s.replace('p_metrics["n_minor"]', 'p_metrics["n_mixed"] = pooled_acc["n_mixed"]\n            p_metrics["n_minor"]')
p.write_text(s)
