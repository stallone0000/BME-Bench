#include "types.hpp"
#include "utility_kernels.cuh"
#include "tuningconfigs.hpp"
#include "pairhmm_kernels.cuh"

static void check(cudaError_t rc){
    if(rc!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
}
template<class T> struct Buffer{
    T *p=nullptr;
    size_t size=0;
    Buffer()=default;
    Buffer(size_t n):size(n*sizeof(T)){
        if(size){
            check(cudaMalloc(&p,size));
            check(cudaMemset(p,255,size));
        }
    }
    Buffer(const std::vector<T>& v):Buffer(v.size()){
        if(size) check(cudaMemcpy(p,v.data(),size,cudaMemcpyHostToDevice));
    }
    Buffer(const Buffer&)=delete;
    Buffer& operator=(const Buffer&)=delete;
    void swap_with(Buffer& o){ std::swap(p,o.p); std::swap(size,o.size); }
    void dump(std::ostream& out) const {
        if(!size) return;
        std::vector<char> data(size);
        check(cudaMemcpy(data.data(),p,size,cudaMemcpyDeviceToHost));
        out.write(data.data(),size);
    }
    ~Buffer(){ if(p) cudaFree(p); }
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
    void schedule(const std::map<FragmentKey,int>& cache,bool resume){
        for(auto& [key,idx]:ids){
            Fragment& job=data[idx];
            job.parent=-1;
            if(!resume) continue;
            int depth=0;
            for(const auto& [fk,slot]:cache){
                int len=int(fk.seq.size());
                if(fk.right!=job.right || len<=depth || len>=int(key.size())) continue;
                if(key.compare(job.right?key.size()-len:0,len,fk.seq)==0){
                    job.parent=slot;
                    depth=len;
                }
            }
            job.n=int(key.size())-depth;
            if(!job.right && depth)
                std::copy(key.begin()+depth,key.end(),job.seq);
            std::fill(job.seq+job.n,job.seq+MAXH,0);
        }
    }
    int intern(const std::string& s,bool right){
        auto [it,fresh]=ids.emplace(s,int(data.size()));
        if(fresh){
            Fragment x{};
            x.n=int(s.size()); x.right=right;
            std::copy(s.begin(),s.end(),x.seq);
            data.push_back(x);
        }
        return it->second;
    }
};

static void run_stream(const StreamMeta& meta, std::istream& in, std::ostream& out){
    const int r=int(meta.reads.size());
    const int cap=meta.cache_cap;
    Buffer<Read> reads(meta.reads);
    for(int i=0;i<r;i++) convert_DNA<<<2,128>>>(reads.p[i].seq,CAP);
    check(cudaGetLastError());

    bool need_seam=false;
    for(const auto& rd:meta.reads) if(rd.m>128) need_seam=true;

    Buffer<Boundary> cache_cur(size_t(r)*cap), cache_next(size_t(r)*cap);
    std::map<FragmentKey,int> resident_slot;
    StreamPlanner planner(cap);

    for(int epoch=0; epoch<meta.num_epochs; ++epoch){
        int h_cnt=0;
        if(!(in>>h_cnt)) throw std::runtime_error("unexpected eof");
        std::vector<std::string> h(h_cnt);
        for(auto& s:h) in>>s;

        EpochPlan plan=planner.plan_epoch(h);
        if(int(plan.cuts.size())!=h_cnt) throw std::runtime_error("plan size");
        if(int(plan.retain.size())>cap) throw std::runtime_error("cache overflow");

        Index miss_left, miss_right;
        std::vector<Edge> edges;
        edges.reserve(h_cnt);
        for(int i=0;i<h_cnt;i++){
            int c=plan.cuts[i], n=int(h[i].size());
            if(c<1 || c>=n) throw std::runtime_error("invalid cut");
            std::string ls=h[i].substr(0,c), rs=h[i].substr(c);
            Edge e{}; e.n=n;
            auto itl=resident_slot.find({false,ls});
            if(itl!=resident_slot.end()){
                e.left=itl->second; e.left_cached=1;
            }else{
                e.left=miss_left.intern(ls,false); e.left_cached=0;
            }
            auto itr=resident_slot.find({true,rs});
            if(itr!=resident_slot.end()){
                e.right=itr->second; e.right_cached=1;
            }else{
                e.right=miss_right.intern(rs,true); e.right_cached=0;
            }
            edges.push_back(e);
        }

        miss_left.schedule(resident_slot,plan.resume);
        miss_right.schedule(resident_slot,plan.resume);
        const int f=int(miss_left.data.size()), b=int(miss_right.data.size());
        Buffer<Fragment> l_buf(miss_left.data), r_buf(miss_right.data);
        Buffer<Edge> e_buf(edges);
        Buffer<int> fwd_ord(miss_left.order()), bwd_ord(miss_right.order());
        Buffer<Boundary> a_buf(size_t(r)*f), z_buf(size_t(r)*b);
        Buffer<Border> seam_buf(need_seam ? size_t(r)*std::max(f,b)*MAXH : 0);
        Buffer<Answer> scores(size_t(r)*h_cnt);

        for(int i=0;i<f;i++) convert_DNA<<<2,256>>>(l_buf.p[i].seq,MAXH);
        for(int i=0;i<b;i++) convert_DNA<<<2,256>>>(r_buf.p[i].seq,MAXH);
        check(cudaGetLastError());

        if(f>0){
            align_partition<false,Layout::groupsize,Layout::numItems>
                <<<dim3((f+3)/4,r),4*Layout::blocksize>>>(reads.p,l_buf.p,a_buf.p,seam_buf.p,fwd_ord.p,f,cache_cur.p,cap);
            check(cudaGetLastError());
        }
        if(b>0){
            align_partition<true,Layout::groupsize,Layout::numItems>
                <<<dim3((b+3)/4,r),4*Layout::blocksize>>>(reads.p,r_buf.p,z_buf.p,seam_buf.p,bwd_ord.p,b,cache_cur.p,cap);
            check(cudaGetLastError());
        }
        join<<<dim3(h_cnt,r),32>>>(reads.p,e_buf.p,cache_cur.p,cap,a_buf.p,f,z_buf.p,b,scores.p);
        check(cudaGetLastError());

        // Validate and apply persistent GPU boundary cache update
        std::vector<CacheCopy> ops;
        ops.reserve(plan.retain.size());
        std::map<FragmentKey,int> next_slot;
        for(int dst=0; dst<int(plan.retain.size()); ++dst){
            const auto& fk=plan.retain[dst];
            if(!next_slot.emplace(fk,dst).second) throw std::runtime_error("duplicate retain");
            auto itc=resident_slot.find(fk);
            if(itc!=resident_slot.end()){
                ops.push_back({0,itc->second,dst});
            }else if(!fk.right){
                auto itl=miss_left.ids.find(fk.seq);
                if(itl==miss_left.ids.end()) throw std::runtime_error("invalid retain left");
                ops.push_back({1,itl->second,dst});
            }else{
                auto itr=miss_right.ids.find(fk.seq);
                if(itr==miss_right.ids.end()) throw std::runtime_error("invalid retain right");
                ops.push_back({2,itr->second,dst});
            }
        }
        if(!ops.empty()){
            Buffer<CacheCopy> ops_buf(ops);
            copy_cache_boundaries<<<dim3(int(ops.size()),r),256>>>(
                cache_cur.p,a_buf.p,z_buf.p,cache_next.p,ops_buf.p,cap,f,b);
            check(cudaGetLastError());
        }
        check(cudaDeviceSynchronize());

        // Emit causal binary outputs for this epoch
        out.write((char*)plan.cuts.data(),size_t(h_cnt)*sizeof(int32_t));
        int32_t mode=plan.resume;
        out.write((char*)&mode,sizeof(mode));
        a_buf.dump(out);
        z_buf.dump(out);
        scores.dump(out);
        int32_t ret_n=int32_t(ops.size());
        out.write((char*)&ret_n,sizeof(int32_t));
        if(ret_n>0) out.write((char*)ops.data(),size_t(ret_n)*sizeof(CacheCopy));

        cache_cur.swap_with(cache_next);
        resident_slot.swap(next_slot);
    }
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
    StreamMeta meta;
    while(meta.load(in)) run_stream(meta,in,out);
    out.close();
}
