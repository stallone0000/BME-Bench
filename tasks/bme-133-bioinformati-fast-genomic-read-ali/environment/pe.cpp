#include "panel.hpp"
struct Score { double dp_max; };
struct mb_hit_t { int rev, ts, te; Score *p; };
struct mb_pestat_t { int lo, hi, failed; double avg, std; };
static inline int mb_insert_dir(const mb_hit_t *h0, const mb_hit_t *h1, int64_t *dist)
{
	int64_t p0, p1;
	p0 = h0->rev? h0->te : h0->ts;
	p1 = h1->rev? h1->te : h1->ts;
	*dist = p0 > p1? p0 - p1 : p1 - p0;
	return ((int32_t)h0->rev << 1 | (int32_t)h1->rev) ^ (p0 < p1? 0 : 3);
}

static inline double mb_pair_score(const mb_hit_t *h0, const mb_hit_t *h1, const mb_pestat_t pes[4], int32_t match_sc)
{
	const double MB_SQRT1_2 = 0.707106781186547524401;
	int32_t dir;
	int64_t dist;
	dir = mb_insert_dir(h0, h1, &dist);
	if (!pes[dir].failed && dist >= pes[dir].lo && dist <= pes[dir].hi) {
		double ns = (dist - pes[dir].avg) / pes[dir].std; // normalized score
		return h0->p->dp_max + h1->p->dp_max + .721 * log(2. * erfc(fabs(ns) * MB_SQRT1_2)) * match_sc; // .721 = 1/log(4)
	}
	return -1.0;
}


double insert_prior(const Library& l, int length, bool rev) {
    Score zero{0};
    mb_hit_t a{0,0,l.span,&zero}, b{1,length-l.span,length,&zero};
    mb_pestat_t pes[4]{};
    pes[1]={2*l.span,2000,0,l.mean,l.sd};
    return exp(mb_pair_score(rev? &b : &a,rev? &a : &b,pes,1));
}

// EXTENSION POINT
vector<Pick> mb_pair(const Library&, const vector<Hit>&) {
    return {};
}
