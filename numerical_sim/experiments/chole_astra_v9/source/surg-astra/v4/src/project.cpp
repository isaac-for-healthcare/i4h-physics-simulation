#include <algorithm>
#include <cmath>
// A double-sided perspective rasterizer. Camera coordinates are right, down, forward.
extern "C" void project(int count,const float *p,const int *tris,int h,int w,float *front,float *back){
 for(int i=0;i<count;i++){
  const float *a=p+3*tris[i*3],*b=p+3*tris[i*3+1],*c=p+3*tris[i*3+2];
  float ux=b[0]-a[0],uy=b[1]-a[1],vx=c[0]-a[0],vy=c[1]-a[1],det=ux*vy-vx*uy;
  if(fabs(det)<1e-8f)continue;
  int i0=std::max(0,(int)ceilf(std::min({a[0],b[0],c[0]}))),i1=std::min(w-1,(int)floorf(std::max({a[0],b[0],c[0]})));
  int j0=std::max(0,(int)ceilf(std::min({a[1],b[1],c[1]}))),j1=std::min(h-1,(int)floorf(std::max({a[1],b[1],c[1]})));
  for(int j=j0;j<=j1;j++)for(int k=i0;k<=i1;k++){
    float s=((k-a[0])*vy-(j-a[1])*vx)/det,t=((j-a[1])*ux-(k-a[0])*uy)/det;
    if(s<-.00001f||t<-.00001f||s+t>1.00001f)continue;
    int ix=j*w+k;
    float z=1.f/((1-s-t)/a[2]+s/b[2]+t/c[2]);
    front[ix]=std::min(front[ix],z);back[ix]=std::max(back[ix],z);
  }
 }
}
