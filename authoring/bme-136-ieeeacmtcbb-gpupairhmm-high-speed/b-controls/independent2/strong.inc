std::vector<int> partition(const std::vector<std::string>& h){
 using namespace std;
 struct Option{int a,b,d;};
 vector<vector<Option>> opts(h.size());
 unordered_map<string,int> ids;
 vector<int> freq,price;
 auto intern=[&](string s){
  auto [it,ok]=ids.emplace(s,ids.size());
  if(ok){freq.push_back(0);price.push_back(120+s.size()-1);}
  freq[it->second]++;
  return it->second;
 };
 for(int i=0;i<h.size();i++){
  int n=h[i].size();
  opts[i].resize(n);
  for(int c=1;c<n;c++)
   opts[i][c]={intern("L"+h[i].substr(0,c)),intern("R"+h[i].substr(c)),abs(2*c-n)};
 }
 vector<int> best,order(h.size());
 iota(order.begin(),order.end(),0);
 double record=1e99;
 mt19937 rng(577);
 for(double power:{0.6,1.,1.4}) for(double penalty:{0.02,0.1,0.25,0.5,1.0}){
  vector<int> cuts(h.size()),uses(freq.size());
  auto update=[&](int i,int delta){
   auto e=opts[i][cuts[i]];
   uses[e.a]+=delta;uses[e.b]+=delta;
  };
  for(int sweep=0;sweep<15;sweep++){
   shuffle(order.begin(),order.end(),rng);
   bool changed=false;
   for(int i:order){
    if(sweep)update(i,-1);
    auto score=[&](int c){
     auto e=opts[i][c];
     auto cost=[&](int x){return sweep?double(uses[x]?0:price[x]):double(price[x])/pow(freq[x],power);};
     return cost(e.a)+cost(e.b)+penalty*e.d;
    };
    int x=sweep?cuts[i]:1;
    double low=score(x);
    for(int c=1;c<opts[i].size();c++){
     double v=score(c);
     if(v<low){low=v;x=c;}
    }
    changed|=x!=cuts[i]; cuts[i]=x;update(i,1);
   }
   if(!changed)break;
  }
  vector<int> lengths[2];
  double score=0;
  for(int i:order){
   auto e=opts[i][cuts[i]];
   score+=0.2*e.d;
   if(uses[e.a])lengths[0].push_back(price[e.a]-120);
   if(uses[e.b])lengths[1].push_back(price[e.b]-120);
   uses[e.a]=uses[e.b]=0;
  }
  for(auto &v:lengths){
   sort(v.rbegin(),v.rend());
   for(int i=0;i<v.size();i++)score+=120+v[i]+12*(v[i/4*4]-v[i]);
  }
  if(score<record){record=score;best=cuts;}
 }
 return best;
}
