#define main verify_main
#include "grader.inc"
#undef main
#include "genome.cpp"
int main(){
    Rng rng(8216545);
    long long checked=0,trans=0,inverted=0;
    double error=0;
    for(int p:MODES) for(int i=0;i<100;i++){
        GeneratedCall c=generate_call(p,i,rng);
        auto& g=c.g;
        assert(g.windows.size()<=200 && g.chromosomes.size()<=7);
        for(auto& path:g.paths){
            set<int> chroms;
            for(int j=0;j<path.nodes.size();j+=2){
                chroms.insert(g.bp[path.nodes[j]].chr);
                inverted+=path.nodes[j]%2;
            }
            trans+=chroms.size()>1;
            auto rows=profile(g,path);
            assert(rows.size()==c.path_dim[path.id]);
            for(int w=0;w<g.windows.size();w++){
                Term* term=nullptr;
                for(auto& t:c.terms[w]) if(t.pid==path.id) term=&t;
                for(int k=0;k<rows.size();k++) for(int f=0;f<6;f++){
                    double a=term?term->copies[k][f]:0.,b=rows[k].waves[w][f];
                    error=max(error,abs(a-b));
                    checked++;
                }
            }
        }
    }
    cout<<"600 random calls, "<<trans<<" translocated paths, "<<inverted<<" reverse intervals, "<<checked<<" fields, max deviation "<<error<<endl;
    assert(error<1e-10);
    // Small explicit graph, two homologs, one reversed bridge, self-circle.
    Genome g;
    g.chromosomes={{1,31,13,15,.32}};
    g.intervals={{1,0,1,19},{1,0,20,26},{1,0,27,31},{1,1,1,6},{1,1,7,31}};
    g.sites={{4,10,1},{0,17,1}};
    g.q2=43;g.q3=65;g.phase_switch=.35;g.swap_prior=.62;
    g.get_derivative_genome({{2,3}});
    g.windows={{1,5,22,.5,-.21,.7,1.1},{1,16,31,-.22,.41,.92,.81}};
    g.late={{{{1,5,22,-.17,.14,.41,.6},{1,5,22,.32,.56,.3,.47}}},
            {{{1,16,31,.22,-.13,.27,.31},{1,16,31,.16,-.24,.41,.3}}}};
    auto out=infer(g);
    auto sums=out;
    for(auto& row:sums) fill(row.begin(),row.end(),0.);
    vector<vector<State>> waves;
    for(auto& p:g.paths) waves.push_back(profile(g,p));
    vector<int> indices(waves.size());
    long double norm=0;
    long long count=0;
    function<void(int,double)> brute=[&](int i,double prior){
        if(i<waves.size()){
            int k=0;
            for(auto& s:waves[i]){
                indices[i]=k++;
                brute(i+1,prior*exp(s.logp));
            }
            return;
        }
        Doses d[2]={};
        for(int j=0;j<i;j++) for(int w=0;w<2;w++) for(int k=0;k<6;k++)
            d[w][k]+=waves[j][indices[j]].waves[w][k];
        for(int H:{0,1}) for(int e:{0,1}) for(int l:{0,1}){
            auto residual=[](Window w,double a,double b){
                double u=(a-w.total)/w.st,v=(b-w.contrast)/w.sc;
                return u*u+v*v;
            };
            double cost=0;
            for(int w=0;w<2;w++){
                auto& x=d[w];
                cost+=residual(g.windows[w],x[0]+x[1],(e?-1:1)*(x[0]-x[1]));
                for(int t:{0,1}){
                    double a=1+(t?x[4]:2*x[0]-x[2]),b=1+(t?x[5]:2*x[1]-x[3]);
                    cost+=residual(g.late[w][H^t],log((a+b+1)/3.),(l?-1:1)*(a-b)/(1+a+b));
                }
            }
            double mass=prior*(H?.62:.38)*(e?.32:.68)*(l==e?.65:.35)*exp(-.5*cost);
            norm+=mass;
            for(int j=0;j<i;j++) sums[j][indices[j]]+=mass;
            sums.back()[2*e+l]+=mass;
            count++;
        }
    };
    brute(0,1.);
    double diff=0;
    for(int i=0;i<out.size();i++) for(int k=0;k<out[i].size();k++)
        diff=max(diff,abs(out[i][k]-double(sums[i][k]/norm)));
    cout<<count<<" joint assignments, max marginal error "<<diff<<endl;
    assert(diff<1e-9);
}
