// ABLATION copy of unitopk_iid.c (14 Dec version). Compiled with -DNOC the no-change interval C is switched off:
// every candidate uses the Hoeffding interval from its first answer (LUCB-style); everything else is identical.
// UNI-TOPK, i.i.d. query model: each query draws a version T ~ D (uniform over all m = M+1 versions,
// base version included) WITH replacement. Candidate: cp versions score o+eps, cm score o-eps, the rest o.
// Interval for mu directly: A2 box [o-eps, o+eps] intersected with C (all answers == o) or H (some answer != o),
// dx = delta / (2 s x (x+1)). No finite-population (D) interval, no cap on queries per candidate.
// stdin: n k M eps delta s seed, then n lines "o cp cm". stdout: Q then the k chosen indices, then per-candidate x.
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <stdint.h>
static uint64_t rs;
static inline uint64_t nx(void){ uint64_t z=(rs+=0x9E3779B97F4A7C15ULL); z=(z^(z>>30))*0xBF58476D1CE4E5B9ULL; z=(z^(z>>27))*0x94D049BB133111EBULL; return z^(z>>31); }
static inline double un(void){ return (nx()>>11)*(1.0/9007199254740992.0); }
int n,k; long M; double eps,dl,sp;
double *o,*S,*L,*U,*pp,*pm; long *x; char *aeq,*inK;
static void box(int i){
  double lo=o[i]-eps, hi=o[i]+eps, xi=(double)x[i];
  if(x[i]>0){
    double dx=dl/(2.0*sp*xi*(xi+1.0)), h, c;
#ifndef NOC
    if(aeq[i]){ h=eps*fmin(1.0,log(1.0/dx)/xi); c=o[i]; }
#else
    if(0){ h=0; c=0; }
#endif
    else { h=eps*sqrt(2.0*log(2.0/dx)/xi); c=S[i]/xi; }
    double plo=fmax(lo,c-h), phi=fmin(hi,c+h);
    if(plo<=phi){ lo=plo; hi=phi; }
  }
  L[i]=lo; U[i]=hi;
}
static void ask(int i){
  double r=un(), v;
  if(r<pp[i]) v=o[i]+eps; else if(r<pp[i]+pm[i]) v=o[i]-eps; else v=o[i];
  x[i]++; S[i]+=v; if(v!=o[i]) aeq[i]=0; box(i);
}
int main(void){
  unsigned long long seed;
  if(scanf("%d %d %ld %lf %lf %lf %llu",&n,&k,&M,&eps,&dl,&sp,&seed)!=7) return 1;
  rs=seed; double m=(double)M+1.0;
  o=malloc(n*sizeof(double)); S=calloc(n,sizeof(double)); L=malloc(n*sizeof(double)); U=malloc(n*sizeof(double));
  pp=malloc(n*sizeof(double)); pm=malloc(n*sizeof(double)); x=calloc(n,sizeof(long)); aeq=malloc(n); inK=malloc(n);
  for(int i=0;i<n;i++){ long cp,cm; if(scanf("%lf %ld %ld",&o[i],&cp,&cm)!=3) return 1; pp[i]=cp/m; pm[i]=cm/m; aeq[i]=1; box(i); }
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
    if(Q>40000000000LL) { fprintf(stderr,"query cap hit\n"); break; }
  }
  printf("%lld",Q); for(int q=0;q<k;q++) printf(" %d",top[q]); printf("\n"); for(int i=0;i<n;i++) printf("%ld ",x[i]); printf("\n");
  return 0;
}
