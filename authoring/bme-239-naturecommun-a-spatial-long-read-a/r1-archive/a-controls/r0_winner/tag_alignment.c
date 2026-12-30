#include <stdint.h>
#include <math.h>
#include <string.h>

#define W 120
#define PRIMER_LENGTH 21
#define LEFT_END (PRIMER_LENGTH + 8)
#define LINKER_END (LEFT_END + 18)
#define P (LINKER_END + 6)
#define N (-12000)
#define T 30
static const char primer[] = "TACACGACGCTCTTCCGATCT";
static const char linker[] = "TCTTCAGCGTTCCCGAGA";
static const char dna[] = "ACGT";

static int max(int a, int b) { return a > b ? a : b; }

typedef struct {
    int match[W], mismatch[W], ins[W];
    int base[W];
    int deletion;
    int terminal;
} Obs;

static void observe(Obs *o, const char *seq, const uint8_t *q) {
    /* The insert uses fixed quality 15. Estimate the error rate from the
       frequency of scores below nine in the tag-bearing prefix. */
    int terminal=119, low=0;
    while (terminal>0 && q[terminal]==15) terminal--;
    o->terminal=terminal+1;
    for (int j=0; j<=terminal; ++j) low += q[j]<9;
    double rate=(low+1.8)/(0.29*(terminal+1)+23.0);
    if (rate>0.24) rate=0.24;
    int sub=(int)round(8*log(rate*0.77));
    int ins=(int)round(8*log(rate*0.35));
    o->deletion=(int)round(8*log(rate*0.32));
    for (int j=0; j<W-1; j++) {
        o->base[j] = (int)(strchr(dna, seq[j])-dna);
        o->match[j] = q[j] < 9 ? -58 : 10;
        o->mismatch[j] = q[j] < 9 ? sub+7 : q[j] <= 16 ? sub : -94;
        o->ins[j] = q[j] < 9 ? ins+7 : q[j] <= 15 ? ins : -96;
    }
}

static int emission(const Obs *o, int j, int b) {
    return b == o->base[j] ? o->match[j] : o->mismatch[j];
}

static int unknown(const Obs *o, int j, int restricted) {
    return max(o->mismatch[j], restricted && o->base[j]==3 ? N : o->match[j]);
}

static void advance(const Obs *o, const int *prev, int *next, int base,
                    int lo, int hi, int truncate) {
    if (lo == 0) {
        next[0] = truncate ? max(prev[0]+o->deletion, 0) : prev[0]+o->deletion;
        lo++;
    }
    for (int j=lo; j<=hi; j++) {
        int score = base < 0 ? unknown(o,j-1,base==-2) : emission(o,j-1,base);
        next[j] = max(max(prev[j-1]+score,prev[j]+o->deletion),next[j-1]+o->ins[j-1]);
    }
}

static void reverse(const Obs *o, const int *prev, int *next, int base) {
    next[W-1] = prev[W-1]+o->deletion;
    for (int j=W-2; j>=0; j--) {
        int score = base < 0 ? unknown(o,j,base==-2) : emission(o,j,base);
        next[j] = max(max(prev[j+1]+score,prev[j]+o->deletion),next[j+1]+o->ins[j]);
    }
}

static int code(char b) { return (int)(strchr(dna,b)-dna); }

static void clear(int *row) {
    for (int j=0; j<W; j++) row[j]=N;
}

static int decode(const Obs *o, const int *prefix, const int *tail, char *out) {
    int dp[10][W];
    memcpy(dp[0], prefix, sizeof(dp[0]));
    for (int i=1;i<=9;i++)
        advance(o,dp[i-1],dp[i],i>=8 ? -2 : -1,0,W-1,0);
    int best=N, end=0;
    for (int j=0;j<W;j++) {
        int s=dp[9][j]+tail[j];
        if (s>best) { best=s; end=j; }
    }
    int j=end;
    for (int i=9;i>0;) {
        if (j>0 && dp[i][j]==dp[i-1][j-1]+unknown(o,j-1,i>=8)) {
            out[i-1] = dna[o->base[j-1]];
            if (i>=8 && out[i-1]=='T') out[i-1]='A';
            if (o->match[j-1]<0) {
                out[i-1] = o->base[j-1]==0 ? 'c' : 'a';
            }
            i--; j--;
        } else if (j==0 || dp[i][j]==dp[i-1][j]+o->deletion) {
            out[--i]='n';
        } else {
            j--;
        }
    }
    out[9]=j;
    out[10]=end;
    return best;
}

void align_tags(const char *seq, const uint8_t *q, const char *tags, int count,
                int16_t *prefixes, int16_t *tails, int16_t *scores, char *calls) {
    Obs o;
    observe(&o,seq,q);
    int f[P+1][W], b[P+1][W], right[10][W], row[2][W];
    int tmpl[P];
    for (int i=0; i<PRIMER_LENGTH; i++) tmpl[i]=code(primer[i]);
    for (int i=21; i<29; i++) tmpl[i]=-1;
    for (int i=29; i<47; i++) tmpl[i]=code(linker[i-LEFT_END]);
    for (int i=LINKER_END; i<P; i++) tmpl[i]=-1;

    /* Use the quality transition at the insert to constrain the tail end.
       The soft right edge allows terminal tag bases with quality 15. */
    int terminal=o.terminal;
    for (int j=0; j<W; j++)
        row[0][j] = (terminal>40 && terminal<110)
            ? (j<terminal ? -75*(terminal-j) : -21*(j-terminal)) : 0;
    for (int i=1;i<=T;i++) reverse(&o,row[(i-1)%2],row[i%2],3);
    for (int j=0;j<W;j++) tails[j]=row[T%2][j];
    memcpy(right[9],row[T%2],sizeof(row[0]));
    for (int i=8;i>=0;i--) reverse(&o,right[i+1],right[i],i>=7 ? -2 : -1);
    memcpy(b[P],right[0],sizeof(row[0]));
    for (int i=P-1;i>=PRIMER_LENGTH;i--) reverse(&o,b[i+1],b[i],tmpl[i]);

    clear(f[0]);
    f[0][0]=0;
    for (int j=1;j<W;j++) f[0][j]=f[0][j-1]+o.ins[j-1];
    for (int i=1;i<=P;i++) advance(&o,f[i-1],f[i],tmpl[i-1],0,W-1,i<=LEFT_END);
    int best=N;
    for (int j=0;j<W;j++) best=max(best,f[P][j]+b[P][j]);
    /* Bound the whitelist alignments using a relaxed template with
       unrestricted tag bases. Keep a band of near-optimal paths. */
    int lo[P+1],hi[P+1];
    for (int i=PRIMER_LENGTH+1;i<=P;i++) {
        lo[i]=W-1; hi[i]=0;
        for (int j=0;j<W;j++)
            if (f[i][j]+b[i][j]>=best-205) {
                if (j<lo[i]) lo[i]=j;
                hi[i]=j;
            }
        if (lo[i]>0) lo[i]--;
        if (hi[i]<W-1) hi[i]++;
    }
    int candidates[128], global=N;
    for (int k=0;k<count;k++) {
        const char *tag=tags+k*14;
        memcpy(row[1],f[PRIMER_LENGTH],sizeof(row[0]));
        for (int i=PRIMER_LENGTH+1;i<=P;i++) {
            int *next=row[i%2];
            clear(next);
            int base = i<=LEFT_END ? code(tag[i-PRIMER_LENGTH-1]) : i<=LINKER_END ? tmpl[i-1] : code(tag[i-LINKER_END+7]);
            advance(&o,row[(i-1)%2],next,base,lo[i],hi[i],i<=LEFT_END);
        }
        int *end=row[P%2], score=N;
        for (int j=0;j<W;j++) {
            prefixes[k*W+j]=end[j];
            score=max(score,end[j]+b[P][j]);
        }
        candidates[k]=score;
        global=max(global,score);
        scores[k]=score;
    }
    for (int k=0;k<count;k++) {
        char *out=calls+11*k;
        if (candidates[k]<global-165) { out[0]=0; continue; }
        for (int j=0;j<W;j++) row[0][j]=prefixes[k*W+j];
        for (int j=0;j<W;j++) row[1][j]=tails[j];
        scores[k]=decode(&o,row[0],row[1],out);
    }
}

void score_umis(const char *seq, const uint8_t *q, const int16_t *pref,
                const int16_t *tail, const char *umis, int count,
                int lo, int hi, int16_t *scores) {
    Obs o;
    observe(&o,seq,q);
    int dp[10][W];
    /* Sorted hypotheses reuse the dynamic programming rows for shared
       UMI prefixes. */
    const char *previous=NULL;
    for (int j=lo;j<=hi;j++) dp[0][j]=pref[j];
    for (int k=0;k<count;k++) {
        const char *u=umis+9*k;
        int i=0;
        if (previous) while(i<9 && u[i]==previous[i]) i++;
        for (;i<9;i++) {
            if (lo) dp[i+1][lo-1]=N;
            advance(&o,dp[i],dp[i+1],code(u[i]),lo,hi,0);
        }
        int best=N;
        for (int j=lo;j<=hi;j++) best=max(best,dp[9][j]+tail[j]);
        scores[k]=best;
        previous=u;
    }
}
