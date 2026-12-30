#pragma once
#include <bits/stdc++.h>
using namespace std;
enum { NONTEL, PTEL, QTEL, COMPLETE };
enum { INTERVAL, REF, VAR };
constexpr int NONE = -1;
inline int CENT_STARTS[23], CENT_ENDS[23];
class breakpoint{
public:
  int id;   // keep increasing when new breakpoints are added
  int cell_ID;
  int path_ID;  // a breakpoint can only belong to one path
  int chr;
  int pos;
  int side;   // 0 left or 1 right, strand in RCK, orientation
  int haplotype;
  bool is_repaired; // end breakpoint has only one connection (not necessarily telomere)
  int left_jid;
  int right_jid;
  bool is_end;  // whether it is at the end of genome or not, correspond to telomere when DSBs are not introduced to telomere regions

  breakpoint(){

  }


  breakpoint(int cell_ID, int id, int chr, int pos, int side, int haplotype, bool is_end, bool is_repaired){
    this->path_ID = -1;
    this->left_jid = -1;
    this->right_jid = -1;

    this->cell_ID = cell_ID;
    this->id = id;
    this->chr = chr;
    this->pos = pos;
    this->side = side;
    this->haplotype = haplotype;
    this->is_end = is_end;
    this->is_repaired = is_repaired;
    // this->is_visited = is_visited;
  }
};
class adjacency{
public:
  int id;
  int cell_ID;
  int path_ID;
  int junc_id1;
  int junc_id2;
  int type;   // 0: interval, 1: reference, 2: variant
  bool is_centromeric; // for interval only
  int telomeric_type;  // for interval only; 0: no telomere; 1: left telomere; 2: right telomere; 3: both telomeres
  bool is_inverted;    // indicative for interval only, as it is hard to define direction of variant adjacency
  int sv_type;   // assigned later based on the two breakpoints

  adjacency(int cell_ID, int id, int path_ID, int junc_id1, int junc_id2, int type, int telomeric_type, int sv_type = NONE){
    this->id = id;
    this->cell_ID = cell_ID;
    this->path_ID = path_ID;
    this->junc_id1 = junc_id1;
    this->junc_id2 = junc_id2;
    this->type = type;
    this->telomeric_type = telomeric_type;
    this->sv_type = sv_type;
    this->is_inverted = false;
    this->is_centromeric = false;
  }
};
inline void get_adjacency_ID(vector<int>& aids, int j1, int j2, map<int, adjacency*>& adjacencies){
  for(auto adjm : adjacencies){
    adjacency* adj = adjm.second;
    if(adj->junc_id1 == j1 && adj->junc_id2 == j2){
      aids.push_back(adj->id);
    }else if(adj->junc_id2 == j1 && adj->junc_id1 == j2){  // inverted
      aids.push_back(adj->id);
    }
  }
}
// a path is a consecutive genomic segment (linear chromosome)
// a connected component in the interval-adjacency graph
class path{
public:
  int id;   // + 1 when printing to facilitate counting
  int cell_ID;
  vector<int> nodes;  // breakpoint IDs
  vector<int> edges;  // adjacency IDs following the derivative chromosome
  int type;  // 0: nonTel; 1: pTel; 2: qTel; 3: ptel to tel (complete)
  int n_centromere;   // counts how many centromeres there are in a defined path
  bool is_circle;
  int sibling;   // Its copy in S phase, used in keep tracking of balanced distribution
  int child_cell_ID;  // The cell ID of its copy in next generation, may be more than one for circular paths, used in keep tracking of balanced distribution

  path(int id, int cell_ID, int type){
    this->id = id;
    this->cell_ID = cell_ID;
    this->type = type;
    this->n_centromere = 0;
    this->is_circle = false;
    this->sibling = -1;
    this->child_cell_ID = -1;
  }
};
  // add one edge into path p, return success status
inline bool update_path_by_adj(path* p, const breakpoint* js, breakpoint* jn, map<int, adjacency*>& adjacencies, int& prev_atype, int verbose = 0){
    // find all the edges connected two breakpoints
    vector<int> aids;
    get_adjacency_ID(aids, js->id, jn->id, adjacencies);
    if(aids.size() == 0) return false;

    int aid = aids[0];
    adjacency* adj = adjacencies[aid];
    int aid2 = -1;
    adjacency* adj2=nullptr;
    if(aids.size() > 1){ // a circle
      aid2 = aids[1];
      adj2 = adjacencies[aid2];
    }

    if(aids.size() == 1 && adj->path_ID == p->id){
      return false;
    }else{ //aids.size() == 2
      if(adj2 && adj->path_ID == p->id && adj2->path_ID == p->id){
        return false;
      }else{
        if(adj2 && adj->path_ID == p->id && adj2->path_ID != p->id){
          aid = aid2;
          adj = adj2;
        }
      }
    }

    if(prev_atype == adj->type){
      throw logic_error("edge order");
    }
    prev_atype = adj->type;

    p->nodes.push_back(jn->id);
    p->edges.push_back(aid);

    // update adjacency direction based on current path
    if(js->id == adj->junc_id2){
      adj->is_inverted = true;
    }else{
      adj->is_inverted = false;
    }
    jn->path_ID = p->id;
    adj->path_ID = p->id;

    if((adj->type == INTERVAL) && (js->chr == jn->chr) &&
      ((js->pos <= CENT_STARTS[js->chr] && jn->pos >= CENT_ENDS[js->chr]) ||
      (jn->pos <= CENT_STARTS[js->chr] && js->pos >= CENT_ENDS[js->chr]))
      ){
        p->n_centromere += 1;
        adj->is_centromeric = true;
    }

    return true;
  }

struct Chrom { int id,length,first,last; double flip; };
struct Interval { int chr,hap,lo,hi; };
struct Site { int interval,after; double weight; };
struct Window { int chr,lo,hi; double total,contrast,st,sc; };
struct Probe { int interval, pos; };
struct Pool { array<Probe,3> probe; int early; array<int,2> slot; };
struct Genome {
  vector<Pool> pools;
  vector<Chrom> chromosomes;
  vector<Interval> intervals;
  vector<Site> sites;
  vector<Window> windows;
  vector<array<Window,2>> late;
  int q2,q3;
  double phase_switch,swap_prior;
  vector<path> paths;
  vector<breakpoint> bp;
  vector<adjacency> edges;

  void set_path_type(path* p, bool closed){
    // verbose = 0;
    p->is_circle = closed;
    int size = p->nodes.size();
    int start = p->nodes[0];
    int end = p->nodes[size - 1];

     // end nodes should be telomere
    if(bp[start].is_end && bp[end].is_end){
      p->type = COMPLETE;
    }else if(bp[start].is_end){  // pTel
      p->type = PTEL;
    }else if(bp[end].is_end){  // qTel
      p->type = QTEL;
    }else{     // nonTel
      p->type = NONTEL;
    }
  }
  void get_derivative_genome(const vector<pair<int,int>>& joins) {
    int length[23]={};
    for(auto c:chromosomes){
      CENT_STARTS[c.id]=c.first;
      CENT_ENDS[c.id]=c.last;
      length[c.id]=c.length;
    }
    int n=intervals.size()*2;
    vector<int> mate(n,-1);
    map<int,adjacency*> index;
    edges.reserve(n);
    auto add=[&](int a,int b,int type){
      int i=edges.size();
      edges.emplace_back(0,i,-1,a,b,type,NONTEL);
      index[i]=&edges.back();
    };
    for(auto x:intervals){
      int i=bp.size();
      bp.emplace_back(0,i,x.chr,x.lo,0,x.hap,x.lo==1,false);
      bp.emplace_back(0,i+1,x.chr,x.hi,1,x.hap,x.hi==length[x.chr],false);
      add(i,i+1,INTERVAL);
    }
    for(auto [a,b]:joins){
      mate[a]=b;
      mate[b]=a;
      add(a,b,VAR);
    }
    // Prefer telomeres, then other free ends, then closed components.
    for(int pass=0;pass<3;pass++) for(int k=0;k<n;k++){
      if(bp[k].path_ID>=0 || (pass==0 && !bp[k].is_end) || (pass<2 && mate[k]>=0)) continue;
      paths.emplace_back(paths.size(),0,NONTEL);
      path& p=paths.back();
      p.nodes.push_back(k);
      bp[k].path_ID=p.id;
      int prev=-1, i=k;
      do{
        int j=prev==INTERVAL ? mate[i] : (i^1);
        if(j<0) break;
        if(!update_path_by_adj(&p,&bp[i],&bp[j],index,prev)) throw logic_error("bad walk");
        i=j;
      }while(i!=k);
      if(i==k) p.nodes.pop_back();
      set_path_type(&p,i==k);
    }
  }
};
using Probabilities=vector<vector<double>>;
Probabilities infer(const Genome&);
