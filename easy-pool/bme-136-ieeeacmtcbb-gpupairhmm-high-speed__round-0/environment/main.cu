#include "types.hpp"
#include "utility_kernels.cuh"
#include "tuningconfigs.hpp"
#include "pairhmm_kernels.cuh"

static void check(cudaError_t rc){
    if(rc!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}
template<class T> struct Buffer{
    T *p;
    size_t size;
    Buffer(size_t n):size(n*sizeof(T)){check(cudaMalloc(&p,size)); check(cudaMemset(p,255,size));}
    Buffer(const std::vector<T>& v):Buffer(v.size()){
        check(cudaMemcpy(p,v.data(),size,cudaMemcpyHostToDevice));
    }
    void dump(std::ostream& out){
        std::vector<char> data(size);
        check(cudaMemcpy(data.data(),p,size,cudaMemcpyDeviceToHost));
        out.write(data.data(),size);
    }
    ~Buffer(){cudaFree(p);}
};
struct Index{
    std::map<std::string,int> ids;
    std::vector<Fragment> data;
    std::vector<int> order()const{
        std::vector<int> perm(data.size());
        std::iota(perm.begin(),perm.end(),0);
        std::stable_sort(perm.begin(),perm.end(),[&](int a,int b){return data[a].n>data[b].n;});
        return perm;
    }
    int intern(const std::string& s,bool right){
        auto [it,fresh]=ids.emplace(s,data.size());
        if(fresh){
            Fragment x{};
            x.n=s.size(); x.right=right;
            std::copy(s.begin(),s.end(),x.seq);
            data.push_back(x);
        }
        return it->second;
    }
};
static void dispatch(const Panel& panel,std::ostream& out){
    const auto& h=panel.hap;
    auto cuts=partition(h);
    if(cuts.size()!=h.size()) throw std::runtime_error("plan size");
    Index left,right;
    std::vector<Edge> edges;
    for(int i=0;i<int(h.size());i++){
        int c=cuts[i], n=h[i].size();
        if(c<1 || c>=n) throw std::runtime_error("invalid cut");
        edges.push_back({left.intern(h[i].substr(0,c),false),right.intern(h[i].substr(c),true),n});
    }
    out.write((char*)cuts.data(),h.size()*sizeof(int));
    int r=panel.reads.size(), f=left.data.size(), b=right.data.size();
    Buffer<Read> reads(panel.reads);
    Buffer<Fragment> l(left.data),u(right.data);
    Buffer<Edge> e(edges);
    Buffer<int> forward(left.order()),backward(right.order());
    Buffer<Boundary> a(r*f),z(r*b);
    Buffer<Answer> scores(r*h.size());
    for(int i=0;i<r;i++) convert_DNA<<<1,128>>>(reads.p[i].seq,CAP);
    for(int i=0;i<f;i++) convert_DNA<<<2,256>>>(l.p[i].seq,MAXH);
    for(int i=0;i<b;i++) convert_DNA<<<2,256>>>(u.p[i].seq,MAXH);
    check(cudaGetLastError());
    align_partition<false,Layout::groupsize,Layout::numItems><<<dim3((f+3)/4,r),4*Layout::blocksize>>>(reads.p,l.p,a.p,forward.p,f);
    check(cudaGetLastError());
    align_partition<true,Layout::groupsize,Layout::numItems><<<dim3((b+3)/4,r),4*Layout::blocksize>>>(reads.p,u.p,z.p,backward.p,b);
    check(cudaGetLastError());
    join<<<dim3(h.size(),r),32>>>(reads.p,e.p,a.p,z.p,f,b,scores.p);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    a.dump(out); z.dump(out); scores.dump(out);
}
int main(int argc,char** argv){
    if(argc!=3) return 2;
    std::ifstream in(argv[1]);
    std::ofstream out(argv[2],std::ios::binary);
    out.exceptions(std::ios::badbit|std::ios::failbit);
    cudaDeviceProp props{};
    check(cudaGetDeviceProperties(&props,0));
    std::cerr<<"CUDA device "<<props.name<<" SM "<<props.major<<"."<<props.minor<<"\n";
    double p[128];
    for(int i=0;i<128;i++) p[i]=pow(10.,-0.1*i);
    check(cudaMemcpyToSymbol(cPH2PR,p,sizeof(p)));
    Panel panel;
    while(panel.load(in)) dispatch(panel,out);
    out.close();
}
