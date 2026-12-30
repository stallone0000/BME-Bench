#include "panel.hpp"
#include "bwt.h"
#include "kalloc.h"
#include "kommon.h"
#include <algorithm>
#include <cassert>
#include <cstring>
#include <numeric>
#include <cstdlib>
void mb_seed_intv_batch(void *km, const mb_bwt_t *bwt, int32_t n_seq, const int32_t *len, uint8_t *const* seq, int32_t min_len, int32_t max_sub_occ, mb_sai_v *v)
{ // identical to mb_seed_intv() though the order of intervals is often different
	const int max_batch_size = 50;
	mb_smem_entry_t *s;
	int32_t i, j, n_s, *nv;

	// first pass: standard SMEMs
	s = Kcalloc(km, mb_smem_entry_t, max_batch_size);
	nv = Kcalloc(km, int32_t, n_seq);
	for (i = 0; i < n_seq; ++i) v[i].n = 0;
	for (i = 0; i < n_seq; i += max_batch_size) {
		int32_t en = i + max_batch_size < n_seq? i + max_batch_size : n_seq;
		for (j = i; j < en; ++j) {
			mb_smem_entry_t *t = &s[j - i];
			t->min_len = min_len;
			t->min_occ = 1;
			t->st = 0, t->en = len[j];
			t->q = seq[j];
			t->v = &v[j];
		}
		mb_bwt_smem_batch(km, bwt, en - i, s);
	}

	// second pass; sub-SMEMs
	for (i = 0; i < n_seq; ++i) nv[i] = v[i].n;
	for (i = n_s = 0; i < n_seq; ++i) {
		for (j = 0; j < nv[i]; ++j) {
			mb_smem_entry_t *t;
			uint32_t st = v[i].a[j].info>>32, en = (uint32_t)v[i].a[j].info;
			if (en - st < min_len * 2 || v[i].a[j].size > max_sub_occ)
				continue;
			t = &s[n_s++];
			t->min_len = (en - st) / 2 > min_len? (en - st) / 2 : min_len;
			t->min_occ = v[i].a[j].size + 1;
			t->st = st, t->en = en;
			t->q = seq[i];
			t->v = &v[i];
			if (n_s == max_batch_size) {
				mb_bwt_smem_batch(km, bwt, n_s, s);
				n_s = 0;
			}
		}
	}
	if (n_s > 0)
		mb_bwt_smem_batch(km, bwt, n_s, s);
	kfree(km, nv);
	kfree(km, s);
}

// Index both molecule orientations in read space. Only the first half
// supplies coordinates. The reflected text completes bidirectional search.
static uint8_t code(char c) {
    return c=='C'? 3 : string("ACGTN").find(c);
}
static mb_bwt_t* panel_index(vector<uint8_t> text) {
    const int half=text.size(), len=half*2;
    for(int i=half-1;i>=0;--i) text.push_back(3-text[i]);
    vector<int> sa(len+1);
    iota(sa.begin(),sa.end(),0);
    sort(sa.begin(),sa.end(),[&](int i,int j) {
        int v=memcmp(text.data()+i,text.data()+j,len-max(i,j));
        return v? v<0 : i>j;
    });
    vector<uint8_t> raw;
    int primary=-1;
    for(int i=0;i<=len;++i) {
        if(sa[i]==0) primary=i;
        else raw.push_back(text[sa[i]-1]);
    }
    auto* idx=mb_bwt_init_from_raw(1,raw.data(),len,primary);
    mb_bwt_gen_sa(idx,3);
    return idx;
}

void mb_anchor(Batch& b) {
    const auto& l=b.panel.lib;
    vector<Locus> x;
    vector<uint8_t> text;
    vector<int> off;
    for(const auto& f:b.panel.frag) {
        string s=f.dna;
        for(int rev=0;rev<2;++rev) {
            if(rev) {
                reverse(s.begin(),s.end());
                for(char& c:s) c=string("TGCA")[string("ACGT").find(c)];
            }
            x.push_back({int(x.size()),f.abundance*insert_prior(l,s.size(),rev),
                {s.substr(0,l.span),s.substr(s.size()-l.span)}});
            off.push_back(text.size());
            for(char c:s) text.push_back(code(c));
        }
    }
    off.push_back(text.size());
    auto* idx=panel_index(text);
    int n=2*b.reads.size();
    vector<mb_sai_v> u(n);
    vector<int> len(n);
    vector<vector<uint8_t>> storage(n);
    vector<uint8_t*> q(n);
    for(int i=0;i<n;i++) {
        for(char c:b.reads[i/2].end[i%2].bases) storage[i].push_back(code(c));
        len[i]=storage[i].size();
        q[i]=storage[i].data();
    }
    mb_seed_intv_batch(nullptr,idx,n,len.data(),q.data(),11,10,u.data());
    b.candidates.resize(n/2);
    vector<bool> ok(x.size());
    for(int i=0;i<n;i++) {
        const string& read=b.reads[i/2].end[i%2].bases;
        for(size_t j=0;j<u[i].n;j++) {
            auto a=u[i].a[j];
            int qs=a.info>>32, span=int(uint32_t(a.info))-qs;
            vector<uint64_t> pos(a.size);
            iota(pos.begin(),pos.end(),a.x[0]);
            mb_bwt_sa_batch(nullptr,idx,pos.size(),pos.data());
            for(auto t:pos) {
                if(t>=text.size()) continue;
                int id=upper_bound(off.begin(),off.end(),int(t))-off.begin()-1;
                int ts=int(t)-(i%2? off[id+1]-l.span : off[id]);
                if(ts<0 || ts+span>l.span || abs(ts-qs)>BAND) continue;
                const auto& ref=x[id].ref[i%2];
                int run=0;
                for(int k=0;k<span;k++) {
                    char r=ref[ts+k],c=read[qs+k];
                    run=(r==c || (r=='C' && c=='T'))? run+1 : 0;
                    if(run>=9) ok[id]=true;
                }
            }
        }
        free(u[i].a);
        if(i%2) {
            for(size_t h=0;h<x.size();h++) if(ok[h]) b.candidates[i/2].push_back(x[h]);
            fill(ok.begin(),ok.end(),false);
        }
    }
    mb_bwt_destroy(idx);
}

// EXTENSION POINT
Extension mb_extend(const Library&, const Read&, const string&) {
    return {};
}
