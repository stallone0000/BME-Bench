from pathlib import Path
p=Path('tests/verifier.cpp')
s=p.read_text().replace('Independent Blind Hidden Workload Generator','Serial family workload generator')
s=s.replace('  int u, v;', '''  int u, v;
  int start, state;  // state = 2 * trajectory + retained parental origin
''').replace('// Fixed hidden','constexpr double fraction[2][3]={{.68,.88,.97},{.03,.29,.92}};\n\n// Fixed hidden')
s=s.replace('{5, 10,','{6, 10,').replace('2026123099ULL);','806475193ULL); // scored').replace('4000','3000')
s=s.replace('LIMITS[5][4]','LIMITS[5][6]')
import re
s=re.sub(r'(    \{0\.\d+, 0\.\d+, 0\.\d+, 0\.\d+)\}',r'\1, 0.30, 0.05}',s)
s=s.replace('  tb.v = rng() & 1;', '''  tb.v = rng() & 1;
  tb.start = u_range(rng,0,1)<.20 ? n : i_range(rng,0,n-1);
  tb.state = i_range(rng,0,3);
  int retained = tb.state%2;
  auto rho = [&](int visit){return fraction[tb.state/2][visit];};''')
s=s.replace('  std::array<std::string, 4> chr;', '  std::array<std::string, 4> chr;')
s=s.replace('  std::vector<std::array<std::array<int, 2>, 4>> counts(n);','  std::vector<std::array<std::array<int, 2>, 4>> counts(n);\n    std::vector<std::array<std::array<int,2>,2>> earlier(n);')
s=s.replace('''        double lam = 0.15 + ex * ((1.0 - leakage[i]) * Ch + leakage[i] * Cother);
        std::poisson_distribution<int> pois(lam);
        counts[i][s][b] = pois(rng);''','''        for(int visit=s==2?0:2;visit<=2;visit++){
          double q=(s==2 && i>=tb.start) ? (h==retained?1:-1)*rho(visit) : 0;
          double lam=.15+ex*((1-leakage[i])*Ch*(1+q)+leakage[i]*Cother*(1-q));
          int count=std::poisson_distribution<int>(lam)(rng);
          if(visit<2) earlier[i][visit][b]=count;
          else counts[i][s][b]=count;
        }''')
s=s.replace('          counts[i][s][b] = pois(rng);','          counts[i][s][b] = pois(rng);\n          if(s==2) for(auto& v:earlier[i]) v[b]=pois(rng);')
s=s.replace('std::fixed << std::setprecision(4)','std::defaultfloat << std::setprecision(17)')
s=re.sub(r"( +)(\(\*out\) << '\\n';\n +\}\n +\}\n\n +(?:double rw_sum|for \(int r = 0;))",r"\1for(auto v:earlier[i]) (*out) << ' ' << v[0] << ' ' << v[1];\n\1\2",s)
start=s.index('    bool is_split')
end=s.index('    int last_site',start)
s=s[:start]+'''    int visit=s==2?i_range(rng,0,2):2;
    bool is_split = u_range(rng,0,1)<split;
    std::vector<int> drawn_h(k);
    // Slot 0 and 1 in normal cells, then slot 0 and 1 in the clone.
    auto ancestry=[&](int slot,int i){
      return slot>=2 && i>=tb.start ? retained : slot%2;
    };
    for(int first=0;first<k;){
      int end=is_split?first+1:k;
      double q=s==2?rho(visit):0;
      double w[4]={1-q,1-q,q,q};
      for(int slot=0;slot<4;slot++) for(int j=first;j<end;j++){
        int i=sites[j];
        if(get_X(s,ancestry(slot,i),i)) w[slot]*=retention[i];
      }
      int slot=std::discrete_distribution<int>(w,w+4)(rng);
      for(int j=first;j<end;j++) drawn_h[j]=ancestry(slot,sites[j]);
      first=end;
    }

'''+s[end:]
s=s.replace("<< s << ' ' << split", "<< s << ' ' << visit << ' ' << split").replace("<< s << ' ' << sp.split_val", "<< s << ' ' << 2 << ' ' << sp.split_val")
s=s.replace('  double gerr_num', '  double tract=0, shift=0, sites=0;\n  double gerr_num').replace('6 + 12 * n','6 + 20 * n')
s=s.replace('  if (tb && gm && pool) {','''  std::array<double,4> prev{};
  double tract=0,shift=0;
  for(int i=0;i<n;i++){
    double sum=0,used=0,delta[3]={};
    double a[4],d[4];
    for(auto& x:a) if(!parse_strict_double(toks[pos++],x) || x<0 || x>1){
      err="invalid_tract_mass"; return false;
    }
    for(auto& x:d) if(!parse_strict_double(toks[pos++],x)){
      err="invalid_contrast"; return false;
    }
    for(int j=0;j<4;j++){
      if(a[j]+1e-6<prev[j] || std::abs(d[j])>a[j]+1e-6){
        err="invalid_tract_or_contrast";return false;
      }
      sum+=a[j]; used+=std::abs(d[j]); prev[j]=a[j];
      if(tb){
        double diff=a[j]-int(i>=tb->start && j==tb->state);
        tract+=diff*diff;
      }
      for(int v=0;v<3;v++) delta[v]+=.5*fraction[j/2][v]*d[j];
    }
    if(sum>1+1e-6 || used>geno[2*n+i][1]+1e-6){
      err="inconsistent_mosaic_mass";return false;
    }
    if(tb){
      double diff=double(i>=tb->start)-sum;
      tract+=diff*diff;
      int h=tb->state%2;
      int sign=i<tb->start?0:tb->chr[2*h][i]-tb->chr[2*(1-h)][i];
      for(int v=0;v<3;v++){
        double residual=delta[v]-.5*fraction[tb->state/2][v]*sign;
        shift+=residual*residual;
      }
    }
  }

  if (tb && gm && pool) {''')
s=s.replace('    auto add_to = [&](Metrics& M) {','    auto add_to = [&](Metrics& M) {\n      M.tract+=tract; M.shift+=shift; M.sites+=n;')
s=s.replace('const double L[4]', 'const double L[6]').replace('      bool p_gerr','      double tr=M.sites?M.tract/M.sites:2, sh=M.sites?M.shift/(3*M.sites):1;\n      bool p_gerr')
start=s.index('           << "    \\"Cis')
end=s.index('           << "    \\"cis_pairs',start)
extra=''
for name,key,index in [('Tract','tr',4),('Shift','sh',5)]:
 extra+=s[start:end].replace('p_ci','(invariants_ok && '+key+'<=L['+str(index)+'])').replace(' ci',' '+key).replace('Cis',name).replace('L[3]',f'L[{index}]')
s=s[:end]+extra+s[end:]
p.write_text(s)
