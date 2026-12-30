namespace panel_planning {

struct Trie {
    struct Node {
        int children[5]{};
        int length=0, support=0;
    };
    std::vector<Node> nodes{1};

    int append(int parent, char letter){
        const int key=letter=='A' ? 0 : letter=='C' ? 1 : letter=='G' ? 2 : letter=='T' ? 3 : 4;
        int child=nodes[parent].children[key];
        if(child==0){
            child=nodes.size();
            const int length=nodes[parent].length+1;
            nodes[parent].children[key]=child;
            nodes.push_back({{},length,0});
        }
        ++nodes[child].support;
        return child;
    }
};

struct Jobs {
    std::vector<int> uses;
    std::array<int, MAXH> histogram{};
    std::array<uint64_t, (MAXH+63)/64> occupied{};
    int work=0, count=0;

    void change(int id, int length, int delta){
        int& use=uses[id];
        const bool wasActive=use!=0;
        use+=delta;
        if(wasActive==(use!=0)) return;
        work+=delta*length;
        count+=delta;
        int& frequency=histogram[length];
        frequency+=delta;
        if(frequency==0 || (delta==1 && frequency==1))
            occupied[length/64]^=uint64_t{1}<<(length%64);
    }

    int idle() const {
        int incomplete=0, longest=0, result=0;
        for(int word=int(occupied.size())-1;word>=0;--word){
            uint64_t bits=occupied[word];
            while(bits){
                const int bit=63-__builtin_clzll(bits);
                bits^=uint64_t{1}<<bit;
                const int length=word*64+bit;
                int frequency=histogram[length];
                if(incomplete){
                    const int fill=std::min(frequency,4-incomplete);
                    result+=fill*(longest-length);
                    incomplete=(incomplete+fill)%4;
                    frequency-=fill;
                }
                if(frequency){
                    longest=length;
                    incomplete=frequency%4;
                }
            }
        }
        return result;
    }
};

class Planner {
    struct Candidate {
        int length, copies=1;
        std::vector<int> left, right, choices;
    };
    struct Move { int candidate, cut; };
    Trie prefixes, suffixes;
    std::vector<Candidate> candidates;
    std::vector<int> inputOrder, cuts, best;
    std::vector<std::vector<Move>> prefixMembers, suffixMembers;
    Jobs left, right;
    int bases=0, imbalance=0, effort=0;
    double average=0, bestScore=std::numeric_limits<double>::infinity();
    bool bestFeasible=false;
    std::mt19937 random{1729};

    double sharingCost(int h, int cut) const {
        const auto& x=candidates[h];
        return double(cut)/prefixes.nodes[x.left[cut]].support
             + double(x.length-cut)/suffixes.nodes[x.right[cut]].support;
    }

    void change(int h, int cut, int delta){
        const auto& x=candidates[h];
        left.change(x.left[cut],cut,delta);
        right.change(x.right[cut],x.length-cut,delta);
        imbalance+=delta*x.copies*std::abs(2*cut-x.length);
    }

    void reset(const std::vector<int>& plan){
        for(int h=0;h<int(cuts.size());++h) change(h,cuts[h],-1);
        cuts=plan;
        for(int h=0;h<int(cuts.size());++h) change(h,cuts[h],1);
    }

    double score(double idleWeight, double balanceWeight,
                 double cutoff=std::numeric_limits<double>::infinity()) const {
        const auto excess=[](double value,double goal){return std::max(0.0,value-goal);};
        const int work=left.work+right.work, jobs=left.count+right.count;
        double result=work+0.24*average*jobs+balanceWeight*imbalance
            +2.0*(excess(left.work,0.104*bases)+excess(right.work,0.104*bases))
            +0.55*average*excess(jobs,0.418*inputOrder.size())
            +2.5*excess(imbalance,0.035*bases);
        if(result<cutoff && idleWeight>0){
            const int idle=left.idle()+right.idle();
            result+=idleWeight*(idle+3.0*excess(idle,0.0048*work));
        }
        return result;
    }

    void remember(){
        const int work=left.work+right.work;
        const int idle=left.idle()+right.idle();
        const bool feasible=left.work<=0.108*bases && right.work<=0.108*bases
            && (left.count+right.count)<=0.432*inputOrder.size()
            && imbalance<=0.039*bases && idle<=0.0068*work;
        const double value=score(5.0,0.60);
        if((feasible && !bestFeasible) || (feasible==bestFeasible && value<bestScore)){
            bestFeasible=feasible;
            bestScore=value;
            best=cuts;
        }
    }

    bool comfortable() const {
        const int work=left.work+right.work;
        return left.work<=0.103*bases && right.work<=0.103*bases
            && (left.count+right.count)<=0.412*inputOrder.size()
            && imbalance<=0.035*bases && left.idle()+right.idle()<=0.0045*work;
    }

    void apply(const std::vector<Move>& moves){
        for(const auto& move:moves){
            change(move.candidate,cuts[move.candidate],-1);
            change(move.candidate,move.cut,1);
            cuts[move.candidate]=move.cut;
        }
    }

    bool tryMoves(const std::vector<Move>& moves,double& current,double idleWeight,
                  double balanceWeight){
        effort+=moves.size();
        for(const auto& move:moves){
            change(move.candidate,cuts[move.candidate],-1);
            change(move.candidate,move.cut,1);
        }
        const double value=score(idleWeight,balanceWeight,current);
        const bool improve=value<current-1e-8;
        for(const auto& move:moves){
            if(improve){
                cuts[move.candidate]=move.cut;
            }else{
                change(move.candidate,move.cut,-1);
                change(move.candidate,cuts[move.candidate],1);
            }
        }
        if(improve) current=value;
        return improve;
    }

    bool singleCuts(const std::vector<int>& order,double& current,double idleWeight,
                    double balanceWeight){
        bool changed=false;
        for(int h:order){
            int chosen=cuts[h];
            change(h,chosen,-1);
            for(int cut:candidates[h].choices){
                ++effort;
                change(h,cut,1);
                const double value=score(idleWeight,balanceWeight,current);
                change(h,cut,-1);
                if(value<current-1e-8){
                    chosen=cut;
                    current=value;
                }
            }
            changed|=chosen!=cuts[h];
            cuts[h]=chosen;
            change(h,chosen,1);
        }
        return changed;
    }

    std::vector<std::vector<int>> groups() const {
        std::map<int,std::vector<int>> byPrefix, bySuffix, byLength, byLeftLength, byRightLength;
        std::vector<int> parent(cuts.size());
        std::iota(parent.begin(),parent.end(),0);
        const auto root=[&](int h){
            while(parent[h]!=h) h=parent[h];
            return h;
        };
        for(int h=0;h<int(cuts.size());++h){
            const auto& x=candidates[h];
            const int cut=cuts[h];
            byPrefix[x.left[cut]].push_back(h);
            bySuffix[x.right[cut]].push_back(h);
            byLength[x.length].push_back(h);
            byLeftLength[cut].push_back(h);
            byRightLength[x.length-cut].push_back(h);
        }
        std::vector<std::vector<int>> result;
        for(auto* side:{&byPrefix,&bySuffix}){
            for(auto& [id,members]:*side){
                if(members.size()<2) continue;
                for(int h:members) parent[root(h)]=root(members.front());
                result.push_back(std::move(members));
            }
        }
        std::map<int,std::vector<int>> components;
        for(int h=0;h<int(cuts.size());++h) components[root(h)].push_back(h);
        for(auto* set:{&components,&byLength,&byLeftLength,&byRightLength}){
            for(auto& [id,members]:*set)
                if(members.size()>1) result.push_back(std::move(members));
        }
        std::sort(result.begin(),result.end());
        result.erase(std::unique(result.begin(),result.end()),result.end());
        return result;
    }

    bool shiftGroups(double& current,double idleWeight,double balanceWeight){
        bool improved=false;
        auto batches=groups();
        std::shuffle(batches.begin(),batches.end(),random);
        std::vector<Move> moves;
        for(const auto& members:batches){
            int low=-MAXH, high=MAXH;
            for(int h:members){
                const auto& x=candidates[h];
                low=std::max(low,x.choices.front()-cuts[h]);
                high=std::min(high,x.choices.back()-cuts[h]);
            }
            int bestShift=0;
            double bestValue=current;
            for(int shift=low;shift<=high;++shift){
                if(shift==0) continue;
                for(int h:members){
                    change(h,cuts[h],-1);
                    change(h,cuts[h]+shift,1);
                }
                effort+=members.size();
                const double value=score(idleWeight,balanceWeight,bestValue);
                for(int h:members){
                    change(h,cuts[h]+shift,-1);
                    change(h,cuts[h],1);
                }
                if(value<bestValue-1e-8){
                    bestValue=value;
                    bestShift=shift;
                }
            }
            if(bestShift){
                moves.clear();
                for(int h:members) moves.push_back({h,cuts[h]+bestShift});
                apply(moves);
                current=bestValue;
                improved=true;
            }
        }
        return improved;
    }

    bool activateFragments(const std::vector<int>& order,double& current,double idleWeight,
                           double balanceWeight){
        std::vector<Move> moves;
        std::vector<uint8_t> seenLeft(left.uses.size()),seenRight(right.uses.size());
        bool improved=false;
        for(int h:order){
            const auto& x=candidates[h];
            for(int cut:x.choices){
                for(bool backward:{false,true}){
                    const int id=backward ? x.right[cut] : x.left[cut];
                    auto& seen=backward ? seenRight : seenLeft;
                    if(seen[id]) continue;
                    seen[id]=1;
                    const auto& members=(backward ? suffixMembers : prefixMembers)[id];
                    if(members.size()<2) continue;
                    moves.clear();
                    for(const auto& member:members)
                        if(cuts[member.candidate]!=member.cut) moves.push_back(member);
                    if(moves.size()>1)
                        improved|=tryMoves(moves,current,idleWeight,balanceWeight);
                }
            }
        }
        return improved;
    }

    void refine(int passes,double idleWeight,double balanceWeight,int budget){
        std::vector<int> order(candidates.size());
        std::iota(order.begin(),order.end(),0);
        double current=score(idleWeight,balanceWeight);
        for(int pass=0;pass<passes && effort<budget;++pass){
            std::shuffle(order.begin(),order.end(),random);
            const bool single=singleCuts(order,current,idleWeight,balanceWeight);
            remember();
            if(comfortable()) break;
            const bool shifted=shiftGroups(current,idleWeight,balanceWeight);
            if(shifted) remember();
            if(comfortable()) break;
            const bool activated=activateFragments(order,current,idleWeight,balanceWeight);
            if(activated) remember();
            if(!(single || shifted || activated) || comfortable()) break;
        }
    }

    std::vector<int> seed(double balanceWeight,int shift,int anchor,bool backward){
        std::vector<int> plan;
        for(int h=0;h<int(candidates.size());++h){
            const auto& x=candidates[h];
            const int target=anchor==0 ? x.length/2+shift
                : (backward ? x.length-anchor : anchor);
            int bestCut=x.choices.front();
            double bestValue=std::numeric_limits<double>::infinity();
            for(int cut:x.choices){
                const double value=sharingCost(h,cut)+balanceWeight*std::abs(cut-target);
                if(value<bestValue){
                    bestValue=value;
                    bestCut=cut;
                }
            }
            plan.push_back(bestCut);
        }
        return plan;
    }

public:
    explicit Planner(const std::vector<std::string>& panel){
        std::map<std::string,int> ids;
        for(const auto& hap:panel){
            const int n=hap.size();
            bases+=n;
            auto [where,fresh]=ids.emplace(hap,candidates.size());
            const int h=where->second;
            inputOrder.push_back(h);
            if(!fresh){
                ++candidates[h].copies;
                continue;
            }
            Candidate x{n,1,std::vector<int>(n),std::vector<int>(n),{}};
            int l=0,r=0;
            for(int cut=1;cut<n;++cut){
                l=prefixes.append(l,hap[cut-1]);
                r=suffixes.append(r,hap[n-cut]);
                x.left[cut]=l;
                x.right[n-cut]=r;
            }
            // Keep midpoint alternatives for scheduling even when they
            // offer no reuse. Consider more distant cuts separately.
            const int radius=std::max(9,n/9);
            for(int cut=std::max(1,n/2-radius);cut<=std::min(n-1,n/2+radius+1);++cut)
                x.choices.push_back(cut);
            candidates.push_back(std::move(x));
        }
        average=double(bases)/panel.size();
        left.uses.resize(prefixes.nodes.size());
        right.uses.resize(suffixes.nodes.size());
        prefixMembers.resize(left.uses.size());
        suffixMembers.resize(right.uses.size());
        for(int h=0;h<int(candidates.size());++h){
            auto& x=candidates[h];
            int low=x.choices.front(), high=x.choices.back();
            double local=std::numeric_limits<double>::infinity();
            for(int cut:x.choices) local=std::min(local,sharingCost(h,cut));
            for(int cut=1;cut<x.length;++cut){
                if(cut>=low && cut<=high) continue;
                if(sharingCost(h,cut)+0.35*std::abs(2*cut-x.length)<local){
                    x.choices.push_back(cut);
                }
            }
            std::sort(x.choices.begin(),x.choices.end());
            for(int cut:x.choices){
                prefixMembers[x.left[cut]].push_back({h,cut});
                suffixMembers[x.right[cut]].push_back({h,cut});
            }
        }
    }

    std::vector<int> run(){
        constexpr int budget=2400000;
        const int middle=int(average)/2;
        std::vector<std::vector<int>> seeds;
        for(double weight:{0.8,2.0,0.25,0.0,8.0}) seeds.push_back(seed(weight,0,0,false));
        for(int shift:{-2,2,-5,5,-9,9}) seeds.push_back(seed(2.0,shift,0,false));
        for(int offset:{0,-4,4}){
            for(bool backward:{false,true})
                seeds.push_back(seed(1.75,0,std::max(1,middle+offset),backward));
        }
        for(int round=0;round<int(seeds.size()) && effort<budget;++round){
            if(std::find(seeds.begin(),seeds.begin()+round,seeds[round])!=seeds.begin()+round)
                continue;
            reset(seeds[round]);
            remember();
            if(comfortable()) break;
            if(round%3==0) refine(2,0.0,0.55,budget);
            refine(4,4.0,0.60,budget);
            if(comfortable()) break;
            refine(3,9.0,0.70,budget);
            if(comfortable()) break;
        }
        reset(best);
        if(!comfortable()) refine(4,6.0,0.75,budget+260000);
        // Revisit local optima after moving a surviving group together.
        // A shift can temporarily split reuse or change two block boundaries.
        constexpr int restartBudget=3300000;
        for(int round=0;round<18 && effort<restartBudget;++round){
            reset(best);
            if(comfortable()) break;
            auto batches=groups();
            if(batches.empty()) break;
            for(int attempt=0;attempt<1+round%3;++attempt){
                const auto& members=batches[random()%batches.size()];
                const int distance=1+random()%(2+round/2);
                const int shift=random()%2 ? distance : -distance;
                std::vector<Move> moves;
                for(int h:members){
                    const auto& x=candidates[h];
                    const int cut=std::clamp(cuts[h]+shift,x.choices.front(),x.choices.back());
                    moves.push_back({h,cut});
                }
                apply(moves);
            }
            const double idleWeight=round%3==0 ? 1.5 : round%3==1 ? 5.0 : 11.0;
            refine(5,idleWeight,0.75,restartBudget);
        }
        std::vector<int> plan;
        for(int h:inputOrder) plan.push_back(best[h]);
        return plan;
    }
};

} // namespace panel_planning

std::vector<int> partition(const std::vector<std::string>& panel){
    return panel_planning::Planner(panel).run();
}

class StreamPlanner {
    int cap_;
    std::deque<FragmentKey> lru_;
public:
    explicit StreamPlanner(int cache_cap) : cap_(cache_cap) {}
    EpochPlan plan_epoch(const std::vector<std::string>& panel) {
        std::vector<int> cuts = partition(panel);
        std::map<FragmentKey, int> deg;
        std::vector<FragmentKey> touched;
        for (int i = 0; i < int(panel.size()); ++i) {
            FragmentKey L{false, panel[i].substr(0, cuts[i])};
            FragmentKey R{true, panel[i].substr(cuts[i])};
            for (const auto& k : {L, R})
                if (deg[k]++ == 0) touched.push_back(k);
        }
        for (const auto& k : touched) {
            auto it = std::find(lru_.begin(), lru_.end(), k);
            if (it != lru_.end()) { lru_.erase(it); lru_.push_front(k); }
            else if (deg[k] >= 2) lru_.push_front(k);
        }
        while (int(lru_.size()) > cap_) lru_.pop_back();
        return {std::move(cuts), std::vector<FragmentKey>(lru_.begin(), lru_.end())};
    }
};
