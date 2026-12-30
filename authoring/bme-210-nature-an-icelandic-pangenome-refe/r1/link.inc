    // Conditional on two captured labels, integrate the sequence of
    // template selections. The order of the two labels is exchangeable.
    struct Bundle {
        const Partition& p;
        int D;
        double v[16][18], joint[18][18], mass[18][18]{};
        explicit Bundle(const Partition& part,const Family& f):p(part),D(2*f.loci) {
            int k=f.h*f.loci;
            for(int i=0;i<p.count;i++) for(int a=0;a<k;a++)
                v[i][a]=f.evidence[p.begin+i][a]+1e-7;
            for(int a=0;a<k;a++) for(int b=0;b<=a;b++) {
                double x=.5*v[0][a],y=.5*v[0][b];
                for(int i=1;i<p.count;i++) {
                    double t=p.switch_prob[i-1],u=(1-t)*x+t*y;
                    y=((1-t)*y+t*x)*v[i][b];
                    x=u*v[i][a];
                }
                joint[a][b]=joint[b][a]=x+y;
            }
        }

        // Include both the singleton and doublet terms, with replacement.
        // The normalizer depends on all copies, including homozygous ones.
        double evaluate(const std::array<int,8>& z,double posterior=0) {
            double total=0,single=0,pair=0;
            for(int i=0;i<D;i++) {
                int a=z[i];
                double x=p.capture[a];
                total+=x;
                single+=x*joint[a][a];
                double sum=x*joint[a][a];
                for(int j=0;j<i;j++) sum+=2*p.capture[z[j]]*joint[a][z[j]];
                pair+=x*sum;
            }
            double s=(1-p.collision)/total,d=p.collision/(total*total);
            double like=s*single+d*pair;
            if(posterior>0) {
                double scale=posterior/like;
                for(int i=0;i<D;i++) {
                    int a=z[i];
                    double x=p.capture[a]*scale;
                    mass[a][a]+=x*s;
                    for(int j=0;j<D;j++) mass[a][z[j]]+=x*d*p.capture[z[j]];
                }
            }
            return like;
        }

        // Sum smoothed source probabilities after marginalizing the trio.
        void emit(Matrix& origin,int k) {
            for(int a=0;a<k;a++) for(int b=0;b<=a;b++) {
                double w=mass[a][b]+(a==b?0:mass[b][a]);
                if(!w) continue;
                double x[16],y[16];
                x[0]=.5*v[0][a]; y[0]=.5*v[0][b];
                for(int i=1;i<p.count;i++) {
                    double t=p.switch_prob[i-1];
                    x[i]=((1-t)*x[i-1]+t*y[i-1])*v[i][a];
                    y[i]=((1-t)*y[i-1]+t*x[i-1])*v[i][b];
                }
                double u=1,r=1;
                for(int i=p.count-1;i>=0;i--) {
                    origin[p.begin+i][a]+=w*x[i]*u;
                    origin[p.begin+i][b]+=w*y[i]*r;
                    if(i) {
                        double t=p.switch_prob[i-1],l=u*v[i][a],h=r*v[i][b];
                        u=(1-t)*l+t*h;
                        r=(1-t)*h+t*l;
                    }
                }
            }
        }
    };

    Row likelihood(const Family& f,int who) const {
        Row weight(G);
        for(auto& p:f.partitions) if(f.member[p.begin]==who) {
            Bundle b(p,f);
            for(int g=0;g<G;g++) weight[g]+=std::log(b.evaluate(genome[g]));
        }
        double best=*std::max_element(weight.begin(),weight.end());
        for(double& w:weight) w=std::exp(std::max(-190.,w-best));
        return weight;
    }

