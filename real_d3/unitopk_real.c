// Algorithm 1 on the real d = 3 scores. Each resume has 8 versions (T_mask 0..7, 0 = as submitted, its score is o_i).
// P is uniform on the 8 versions; every query draws v ~ P independently. Interval: [o-eps, o+eps] intersected with
// C (all answers == o) or H (some answer != o), dx = delta/(2 s x (x+1)) -- identical to unitopk_iid.c.
// LLM calls with caching = number of distinct (i, v) with v != 0 drawn (the base score is already known).
// Compile with -DNOC to switch C off (ablation). stdin: n k eps delta s seed, then n lines of 8 scores.
// stdout: Q calls top_1..top_k
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <stdint.h>
static uint64_t rs;
static inline uint64_t nx(void){ uint64_t z=(rs+=0x9E3779B97F4A7C15ULL); z=(z^(z>>30))*0xBF58476D1CE4E5B9ULL; z=(z^(z>>27))*0x94D049BB133111EBULL; return z^(z>>31); }
int n,k; double eps,dl,sp; double (*f)[8]; double *S,*L,*U; long *x; char *aeq,*inK; unsigned char *seen;
static void box(int i){
  double o=f[i][0], lo=o-eps, hi=o+eps, xi=(double)x[i];
  if(x[i]>0){
    double dx=dl/(2.0*sp*xi*(xi+1.0)), h, c;
#ifndef NOC
    if(aeq[i]){ h=eps*fmin(1.0,log(1.0/dx)/xi); c=o; } else
#endif
    { h=eps*sqrt(2.0*log(2.0/dx)/xi); c=S[i]/xi; }
    double plo=fmax(lo,c-h), phi=fmin(hi,c+h); if(plo<=phi){ lo=plo; hi=phi; }
  }
  L[i]=lo; U[i]=hi;
}
static void ask(int i){ int v=(int)(nx()%8); double a=f[i][v]; seen[i]|=(unsigned char)(1u<<v); x[i]++; S[i]+=a; if(a!=f[i][0]) aeq[i]=0; box(i); }
int main(void){
  unsigned long long seed;
  if(scanf("%d %d %lf %lf %lf %llu",&n,&k,&eps,&dl,&sp,&seed)!=6) return 1; rs=seed;
  f=malloc(n*sizeof *f); S=calloc(n,sizeof(double)); L=malloc(n*sizeof(double)); U=malloc(n*sizeof(double));
  x=calloc(n,sizeof(long)); aeq=malloc(n); inK=malloc(n); seen=calloc(n,1);
  for(int i=0;i<n;i++){ for(int v=0;v<8;v++) if(scanf("%lf",&f[i][v])!=1) return 1; aeq[i]=1; box(i); }
  int *top=malloc(k*sizeof(int)); long long Q=0;
  for(;;){
    int cnt=0;
    for(int i=0;i<n;i++){ int p=cnt;
      while(p>0){ int j=top[p-1]; if(L[i]>L[j]||(L[i]==L[j]&&U[i]>U[j])) p--; else break; }
      if(p<k){ int end=cnt<k?cnt:k-1; for(int q=end;q>p;q--) top[q]=top[q-1]; top[p]=i; if(cnt<k) cnt++; } }
    for(int i=0;i<n;i++) inK[i]=0; for(int q=0;q<k;q++) inK[top[q]]=1;
    int is=top[k-1], js=-1; for(int i=0;i<n;i++) if(!inK[i]&&(js<0||U[i]>U[js])) js=i;
    if(L[is]>=U[js]) break;
    ask(js); ask(is); Q+=2;
  }
  long calls=0; for(int i=0;i<n;i++){ unsigned char b=seen[i]&0xFE; while(b){ calls+=b&1; b>>=1; } }
  printf("%lld %ld",Q,calls); for(int q=0;q<k;q++) printf(" %d",top[q]); printf("\n"); return 0;
}
