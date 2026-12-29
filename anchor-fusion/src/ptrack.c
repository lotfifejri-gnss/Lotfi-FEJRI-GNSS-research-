/* track one C/A signal; dump 1 ms prompts, code delay and carrier phase; then P(Y) W-rate energy against extra delay
   usage below through ctypes */
#include <math.h>
#include <stdlib.h>
#define TP 6.283185307179586
/* x: interleaved float iq; ca: 1023 +-1 ; tau0: sample time (s) at which a code period starts; returns arrays per ms */
void track(const float*x,long n,double fs,const signed char*ca,double tau0,double fd0,int K,double*I,double*Q,double*T,double*PH){
  double t=tau0,fd=fd0,ph=0,fq=fd0,wn=15./.53,wn2=25./.53; double lastI=0,lastQ=0;
  for(int k=0;k<K;k++){ double rate=1.023e6*(1+fd/1575.42e6),per=1023./rate; long a=(long)ceil(t*fs),b=(long)ceil((t+per)*fs); if(b>=n)return;
    double ip=0,qp=0,ie=0,qe=0,il=0,ql=0; double p0=ph+fq*(a/fs-t);
    for(long i=a;i<b;i++){ double c=(i/fs-t)*rate,p=p0+fq*(i-a)/fs; double cs=cos(TP*p),sn=sin(TP*p),u=x[2*i]*cs+x[2*i+1]*sn,v=x[2*i+1]*cs-x[2*i]*sn;
      int j=(int)floor(c); j=(j%1023+1023)%1023; int e=(int)floor(c+.25),l=(int)floor(c-.25); e=(e%1023+1023)%1023; l=(l%1023+1023)%1023;
      ip+=ca[j]*u;qp+=ca[j]*v;ie+=ca[e]*u;qe+=ca[e]*v;il+=ca[l]*u;ql+=ca[l]*v;}
    I[k]=ip;Q[k]=qp;T[k]=t;PH[k]=ph; double e=atan(qp/ip)/TP; 
    if(k<800&&k>0){ double d=ip*lastI+qp*lastQ,c=qp*lastI-ip*lastQ; double fe=atan2(c*(d<0?-1:1),fabs(d))/TP/per; fq+= (k<400?0.05:0.01)*fe; }
    lastI=ip;lastQ=qp; ph+=fq*per+1.414*wn*e*per; fq+=wn*wn*e*per; fd=fq;
    double E=hypot(ie,qe),L=hypot(il,ql); double ce=(E-L)/(E+L)*0.75; /* chips */ t+=per; t-=ce/1.023e6*(k<1000?0.02:0.004)*1.0; }
}
/* W-rate energy: chips p[] start at chip index of ms k0 ; for each lag (chips) returns mean square on Q and I of 20-chip sums, and count */
void wrate(const float*x,double fs,const signed char*p,long np_,const double*T,const double*PH,int k0,int k1,const double*lag,int nl,int off,double*q2,double*i2,double*cnt){
  int G=16; for(int l=0;l<nl;l++){q2[l]=i2[l]=cnt[l]=0;}
  double*A=calloc(nl,8),*B=calloc(nl,8); long*wl=malloc(nl*sizeof(long)); for(int l=0;l<nl;l++)wl[l]=-1;
  for(int k=k0;k<k1;k++){ double t=T[k],per=T[k+1]-t,rate=10230./per; long a=(long)ceil(t*fs),b=(long)ceil((t+per)*fs); double dph=PH[k+1]-PH[k];
    for(long i=a;i<b;i++){ double s=i/fs-t,ph=PH[k]+dph*s/per,cs=cos(TP*ph),sn=sin(TP*ph),u=x[2*i]*cs+x[2*i+1]*sn,v=x[2*i+1]*cs-x[2*i]*sn; double c=s*rate+(double)(k-k0)*10230.;
      for(int l=0;l<nl;l++){ double cc=c-lag[l]; long j=(long)floor(cc)+64; if(j<0||j>=np_)continue; long w=(j+off)/20; if(w!=wl[l]){ if(wl[l]>=0){q2[l]+=B[l]*B[l];i2[l]+=A[l]*A[l];cnt[l]++;} A[l]=B[l]=0;wl[l]=w;} A[l]+=p[j]*u;B[l]+=p[j]*v; } } }
  free(A);free(B);free(wl);
}
