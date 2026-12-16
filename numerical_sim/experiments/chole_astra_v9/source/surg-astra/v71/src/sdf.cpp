#include <algorithm>
#include <cmath>
using namespace std;
extern "C" void sweep(int n,const float* pts,int nx,int ny,int nz,float h,float* f){
 for(int i=0;i<n;i++){
  const float *p=pts+4*i;
  const float r=p[3]+2*h;
  for(int a=max(0,int((p[0]-r)/h));a<min(nx,2+int((p[0]+r)/h));a++){
   float x=a*h-p[0];
   for(int b=max(0,int((p[1]-r)/h));b<min(ny,2+int((p[1]+r)/h));b++){
    float y=b*h-p[1],t=x*x+y*y;
    if(t>r*r)continue;
    float* row=f+(a*ny+b)*nz;
    for(int c=max(0,int((p[2]-r)/h));c<min(nz,2+int((p[2]+r)/h));c++){
      float z=c*h-p[2]; row[c]=min(row[c],sqrtf(t+z*z)-p[3]);
    }
   }
  }
 }
}
// Odd-even scan conversion of a closed triangle surface with off-grid XY samples.
extern "C" void fill(int n,const double *v,int nx,int ny,int nz,unsigned char *img){
 for(int i=0;i<n;i++){
  const double *a=v+i*9,*b=a+3,*c=b+3;
  double bx=b[0]-a[0],by=b[1]-a[1],cx=c[0]-a[0],cy=c[1]-a[1],det=bx*cy-by*cx;
  if(abs(det)<1e-12)continue;
  for(int x=max(0,int(min({a[0],b[0],c[0]})));x<min(nx,1+int(max({a[0],b[0],c[0]})));x++)
   for(int y=max(0,int(min({a[1],b[1],c[1]})));y<min(ny,1+int(max({a[1],b[1],c[1]})));y++){
    double s=((x-a[0])*cy-(y-a[1])*cx)/det,t=((y-a[1])*bx-(x-a[0])*by)/det;
    if(s<0||t<0||s+t>1)continue;
    int z=ceil(a[2]+s*(b[2]-a[2])+t*(c[2]-a[2]));
    if(z>=0&&z<nz) img[(x*ny+y)*nz+z]^=1;
   }
 }
 for(int i=0;i<nx*ny;i++){unsigned char* p=img+i*nz;for(int z=1;z<nz;z++)p[z]^=p[z-1];}
}
