#include <vector>
#include <cmath>
#include <algorithm>
extern "C" __declspec(dllexport) void post(int n,int k,const double* x,double* p){
 const int L=1<<k;
 std::vector<double> f(L),r(L),w(n*k);
 std::fill(p,p+n*k,0.);
 for(int i=0;i<n*k;++i)w[i]=std::exp(x[i]);
 f[0]=1.;
 for(int s=0;s<L;++s){
  int i=__builtin_popcount(s);
  if(i==n){r[s]=1.;continue;}
  if(i>n)continue;
  for(int m=L-1-s;m;m&=m-1){
   int j=__builtin_ctz(m);
   f[s|(1<<j)]+=f[s]*w[i*k+j];
  }
 }
 for(int s=L-1;s>=0;--s){
  int i=__builtin_popcount(s);
  if(i>=n)continue;
  for(int m=L-1-s;m;m&=m-1){
   int j=__builtin_ctz(m);
   double d=w[i*k+j]*r[s|(1<<j)];
   r[s]+=d;p[i*k+j]+=f[s]*d;
  }
 }
 for(int i=0;i<n*k;++i)p[i]/=r[0];
}
