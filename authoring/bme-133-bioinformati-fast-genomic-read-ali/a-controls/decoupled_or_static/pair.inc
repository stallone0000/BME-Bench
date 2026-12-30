// Individual best alignments under independent chemistry mixtures.
vector<Pick> mb_pair(const Library& l,const vector<Hit>& hits) {
    double best=-1;
    Pick winner{};
    for(int h=0;h<int(hits.size());h++) {
        double score=hits[h].locus.prior;
        int idx[2]{};
        for(int j=0;j<2;j++) {
            double peak=-1;
            auto& rows=hits[h].ext[j].rows;
            for(int a=0;a<int(rows.size());a++) {
                auto& v=rows[a].value;
                double w=(1-l.mix)*v[0]+l.mix*v[1];
                if(w>peak) peak=w,idx[j]=a;
            }
            score*=peak;
        }
        if(score>best) best=score,winner={h,idx[0],idx[1]};
    }
    return {winner};
}
