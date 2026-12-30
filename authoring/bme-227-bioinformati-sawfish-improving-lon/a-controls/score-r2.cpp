#define main benchmark_main
#include "/tests/verifier.cpp"
#undef main
#include <cassert>
#include <cmath>
int main(){
  // At K=1, course 1 maternal retention, child 2 has signed changes
  // 0, +rho/2, -rho/2. The other child inherits B,D.
  TruthBlock truth{0,3,{"001","110","010","010"},1,1,1,3};
  std::string line="001 110 010 010 1 1";
  for(int g:{1,1,1,0,2,0,0,1,1,1,2,0})
    for(int k=0;k<3;k++) line+=k==g?" 1":" 0";
  line+=" 1 0 0 0 0 0 0 0 0 0 0 0";
  std::string good=" 0 0 0 0 0 0 0 0 0 0 0 1 0 0 0 1 0 0 0 1 0 0 0 -1";
  auto check=[&](std::string tail,bool ok){
    Metrics g,p;
    std::string why;
    bool valid=validate_and_score_line(line+tail,3,&truth,&g,&p,why);
    if(valid!=ok) {std::cerr<<why<<std::endl;abort();}
    if(valid){
      assert(g.gerr_num==0 && g.gbrier_num==0 && g.path_num==0 && g.cis_num==0 && g.cis_den==4);
      assert(p.shift==g.shift && p.tract==g.tract && g.sites==3);
    } else std::cout<<why<<std::endl;
    return g;
  };
  auto a=check(good,true);
  assert(a.shift==0&&a.tract==0);
  std::string zero=" 0 0 0 0 0 0 0 0";
  auto b=check(zero+zero+zero,true);
  assert(b.tract==4&&std::abs(b.shift-.5*(.03*.03+.29*.29+.92*.92))<1e-12);
  check(good+" 0",false);
  check(zero+zero+" 0 0 0 nan 0 0 0 0",false);
  check(zero+zero+" 0 0 1 1 0 0 0 0",false);
  check(zero+" 0 1 0 0 0 0 0 0"+zero,false);
  check(zero+zero+" 0 0 0 0 0 0 0 1",false);
  std::string contra=" 1 0 0 0 1 0 0 0";
  check(contra+contra+contra,false);
  std::cout<<"scoring audit passed"<<std::endl;
}
