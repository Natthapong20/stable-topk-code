// UNI-TOPK with versions drawn i.i.d. from a general distribution P over d binary irrelevant attributes.
// P is a mixture of product distributions: component c (weight w_c) sets attribute j to 1 with probability q_cj.
// Score model: f_i(v) = o_i + eps*(1[v matches pattern A_i] - 1[v matches pattern B_i]); a stable candidate has no patterns.
// Interval for mu_i = E_{v~P}[f_i(v)]: [o-eps, o+eps] intersected with C (all answers == o) or H (some answer != o),
// dx = delta/(2 s x (x+1)). The algorithm sees only the answers; it does not use P.
// LLM calls with caching = number of distinct (candidate, version) pairs queried, counted with a hash set.
// stdin: n k d eps delta s seed C; then C lines "w q_1..q_d"; then n lines "o nA a1 b1 .. nB a1 b1 ..".
// stdout: line 1 "Q distinct top_1..top_k"; line 2 per-candidate x.
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <stdint.h>
#include <string.h>
static uint64_t rs;
static inline uint64_t nx(void){ uint64_t z=(rs+=0x9E3779B97F4A7C15ULL); z=(z^(z>>30))*0xBF58476D1CE4E5B9ULL; z=(z^(z>>27))*0x94D049BB133111EBULL; return z^(z>>31); }
static inline double un(void){ return (nx()>>11)*(1.0/9007199254740992.0); }
int n,k,d,C; double eps,dl,sp;
double *o,*S,*L,*U,*w; uint64_t **qt; long *x; char *aeq,*inK;
uint32_t *maskA,*bitsA,*maskB,*bitsB;
// hash set of (i,v) keys
uint64_t *ht; uint64_t hcap, hcnt;
static void hins(uint64_t key);
static void hgrow(void){ uint64_t oc=hcap,*old=ht; hcap*=2; ht=malloc(hcap*8); memset(ht,0xff,hcap*8); hcnt=0;
  for(uint64_t a=0;a<oc;a++) if(old[a]!=UINT64_MAX) hins(old[a]); free(old); }
static void hins(uint64_t key){ if(2*(hcnt+1)>hcap) hgrow(); uint64_t h=key*0x9E3779B97F4A7C15ULL, a=h&(hcap-1);
  while(ht[a]!=UINT64_MAX){ if(ht[a]==key) return; a=(a+1)&(hcap-1); } ht[a]=key; hcnt++; }
static void box(int i){
  double lo=o[i]-eps, hi=o[i]+eps, xi=(double)x[i];
  if(x[i]>0){
    double dx=dl/(2.0*sp*xi*(xi+1.0)), h, c;
    if(aeq[i]){ h=eps*fmin(1.0,log(1.0/dx)/xi); c=o[i]; }
    else { h=eps*sqrt(2.0*log(2.0/dx)/xi); c=S[i]/xi; }
    double plo=fmax(lo,c-h), phi=fmin(hi,c+h);
    if(plo<=phi){ lo=plo; hi=phi; }
  }
  L[i]=lo; U[i]=hi;
}
static uint32_t draw(void){
  int c=0; if(C>1){ double r=un(), acc=0; for(c=0;c<C-1;c++){ acc+=w[c]; if(r<acc) break; } }
  uint32_t v=0; for(int j=0;j<d;j++) if(nx()<qt[c][j]) v|=(1u<<j); return v;
}
static void ask(int i){
  uint32_t v=draw(); hins(((uint64_t)i<<32)|v);
  int mA = maskA[i] && ((v&maskA[i])==bitsA[i]), mB = maskB[i] && ((v&maskB[i])==bitsB[i]);
  double f=o[i]+eps*(mA-mB);
  x[i]++; S[i]+=f; if(mA!=mB) aeq[i]=0; box(i);
}
static int readpat(uint32_t *mask,uint32_t *bits){ int r; if(scanf("%d",&r)!=1) return 0; *mask=0; *bits=0;
  for(int t=0;t<r;t++){ int a,b; if(scanf("%d %d",&a,&b)!=2) return 0; *mask|=1u<<a; if(b) *bits|=1u<<a; } return 1; }
int main(void){
  unsigned long long seed;
  if(scanf("%d %d %d %lf %lf %lf %llu %d",&n,&k,&d,&eps,&dl,&sp,&seed,&C)!=8) return 1;
  rs=seed; w=malloc(C*sizeof(double)); qt=malloc(C*sizeof(uint64_t*));
  for(int c=0;c<C;c++){ qt[c]=malloc(d*sizeof(uint64_t)); if(scanf("%lf",&w[c])!=1) return 1;
    for(int j=0;j<d;j++){ double q; if(scanf("%lf",&q)!=1) return 1; qt[c][j]=(q>=1.0)?UINT64_MAX:(uint64_t)(q*18446744073709551616.0); } }
  o=malloc(n*sizeof(double)); S=calloc(n,sizeof(double)); L=malloc(n*sizeof(double)); U=malloc(n*sizeof(double));
  x=calloc(n,sizeof(long)); aeq=malloc(n); inK=malloc(n);
  maskA=malloc(n*4); bitsA=malloc(n*4); maskB=malloc(n*4); bitsB=malloc(n*4);
  for(int i=0;i<n;i++){ if(scanf("%lf",&o[i])!=1) return 1; if(!readpat(&maskA[i],&bitsA[i])||!readpat(&maskB[i],&bitsB[i])) return 1; aeq[i]=1; box(i); }
  hcap=1<<16; hcnt=0; ht=malloc(hcap*8); memset(ht,0xff,hcap*8);
  int *top=malloc(k*sizeof(int)); long long Q=0;
  for(;;){
    int cnt=0;
    for(int i=0;i<n;i++){
      int p=cnt;
      while(p>0){ int j=top[p-1]; if(L[i]>L[j] || (L[i]==L[j] && U[i]>U[j])) p--; else break; }
      if(p<k){ int end = cnt<k?cnt:k-1; for(int q=end;q>p;q--) top[q]=top[q-1]; top[p]=i; if(cnt<k) cnt++; }
    }
    for(int i=0;i<n;i++) inK[i]=0; for(int q=0;q<k;q++) inK[top[q]]=1;
    int is=top[k-1]; int js=-1;
    for(int i=0;i<n;i++) if(!inK[i] && (js<0 || U[i]>U[js])) js=i;
    if(L[is]>=U[js]) break;
    ask(js); ask(is); Q+=2;
    if(Q>4000000000LL) { fprintf(stderr,"query cap hit\n"); break; }
  }
  printf("%lld %llu",Q,(unsigned long long)hcnt); for(int q=0;q<k;q++) printf(" %d",top[q]); printf("\n");
  for(int i=0;i<n;i++) printf("%ld ",x[i]); printf("\n");
  return 0;
}
