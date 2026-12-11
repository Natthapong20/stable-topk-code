// UNI-TOPK core, same rules as uni_topk.py (gamma = 0).
// Each candidate: base score o, M other versions: cp versions score o+eps, cm score o-eps, rest score o.
// Versions are asked in a uniformly random order without replacement (exact: multivariate hypergeometric draws).
// Box for nu: D always; alleq -> D ∩ C; else D ∩ H; dx = delta / (2 s x (x+1)). Box for mu = (o + M*nu)/m.
// stdin: n k M eps delta s seed, then n lines "o cp cm". stdout: Q then the k chosen indices.
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <stdint.h>

static uint64_t rs;
static inline uint64_t nx(void){ uint64_t z=(rs+=0x9E3779B97F4A7C15ULL); z=(z^(z>>30))*0xBF58476D1CE4E5B9ULL; z=(z^(z>>27))*0x94D049BB133111EBULL; return z^(z>>31); }
static inline double un(void){ return (nx()>>11)*(1.0/9007199254740992.0); }

int n,k; long M; double eps,dl; double sp;
double *o,*S,*L,*U; long *x,*rp,*rm; char *aeq,*inK;

static void box(int i){
  double m=(double)M+1.0, xi=(double)x[i];
  double lo=(S[i]+(M-x[i])*(o[i]-eps))/M, hi=(S[i]+(M-x[i])*(o[i]+eps))/M;
  if(x[i]>0 && x[i]<M){
    double dx=dl/(2.0*sp*xi*(xi+1.0)), h, c;
    if(aeq[i]){ h=eps*fmin(1.0,log(1.0/dx)/xi); c=o[i]; }
    else { h=eps*sqrt(2.0*log(2.0/dx)/xi); c=S[i]/xi; }
    double plo=fmax(lo,c-h), phi=fmin(hi,c+h);
    if(plo<=phi){ lo=plo; hi=phi; }
  }
  L[i]=(o[i]+M*lo)/m; U[i]=(o[i]+M*hi)/m;
}
static int ask(int i){
  if(x[i]>=M || U[i]-L[i]<=1e-12) return 0;
  long rem=M-x[i]; double r=un()*rem, v;
  if(r<rp[i]){ v=o[i]+eps; rp[i]--; }
  else if(r<rp[i]+rm[i]){ v=o[i]-eps; rm[i]--; }
  else v=o[i];
  x[i]++; S[i]+=v; if(v!=o[i]) aeq[i]=0; box(i); return 1;
}
int main(void){
  unsigned long long seed;
  if(scanf("%d %d %ld %lf %lf %lf %llu",&n,&k,&M,&eps,&dl,&sp,&seed)!=7) return 1;
  rs=seed;
  o=malloc(n*sizeof(double)); S=calloc(n,sizeof(double)); L=malloc(n*sizeof(double)); U=malloc(n*sizeof(double));
  x=calloc(n,sizeof(long)); rp=malloc(n*sizeof(long)); rm=malloc(n*sizeof(long)); aeq=malloc(n); inK=malloc(n);
  for(int i=0;i<n;i++){ if(scanf("%lf %ld %ld",&o[i],&rp[i],&rm[i])!=3) return 1; aeq[i]=1; box(i); }
  int *top=malloc(k*sizeof(int)); long long Q=0;
  for(;;){
    // top-k by L (ties: larger U, then smaller index)
    int cnt=0;
    for(int i=0;i<n;i++){
      int p=cnt;
      while(p>0){ int j=top[p-1]; if(L[i]>L[j] || (L[i]==L[j] && U[i]>U[j])) p--; else break; }
      if(p<k){ int end = cnt<k?cnt:k-1; for(int q=end;q>p;q--) top[q]=top[q-1]; top[p]=i; if(cnt<k) cnt++; }
    }
    for(int i=0;i<n;i++) inK[i]=0; for(int q=0;q<k;q++) inK[top[q]]=1;
    int is=top[k-1]; int js=-1;
    for(int i=0;i<n;i++) if(!inK[i] && (js<0 || U[i]>U[js])) js=i;
    if(L[is]>=U[js]-1e-12) break;
    int mv=ask(js); mv+=ask(is); Q+=mv;
    if(!mv) break;
  }
  printf("%lld",Q); for(int q=0;q<k;q++) printf(" %d",top[q]); printf("\n"); for(int i=0;i<n;i++) printf("%ld ",x[i]); printf("\n");
  return 0;
}
