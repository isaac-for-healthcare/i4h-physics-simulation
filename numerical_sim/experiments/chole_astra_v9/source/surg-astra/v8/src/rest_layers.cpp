// Surface rasterizer for the offline CMR casebook. Positive camera depth, +Y down.
#include <algorithm>
#include <cmath>
extern "C" void surface(int n, const int* faces, const float* xyz, const float* uv,
        const float* normals, int w, int h, float focal, const unsigned char* tex,
        int tw, int th, float* depth, float* rgba) {
    for (int k=0;k<n;k++) {
        auto f=faces+3*k;
        auto a=xyz+3*f[0], b=xyz+3*f[1], c=xyz+3*f[2];
        // Only the enclosing wall can reach the near plane, outside this field of view.
        if (std::min({a[2],b[2],c[2]}) < 0.5f) continue;
        auto px=[&](const float* v){return v[0]*focal/v[2]+w*.5f-.5f;};
        auto py=[&](const float* v){return v[1]*focal/v[2]+h*.5f-.5f;};
        float ax=px(a), ay=py(a), bx=px(b), by=py(b), cx=px(c), cy=py(c);
        float ux=bx-ax, uy=by-ay, vx=cx-ax, vy=cy-ay, det=ux*vy-vx*uy;
        if (det>=-1.e-8f) continue;
        int left=std::max(0,int(std::ceil(std::min({ax,bx,cx}))));
        int right=std::min(w-1,int(std::floor(std::max({ax,bx,cx}))));
        int top=std::max(0,int(std::ceil(std::min({ay,by,cy}))));
        int bottom=std::min(h-1,int(std::floor(std::max({ay,by,cy}))));
        for(int j=top;j<=bottom;++j) for(int i=left;i<=right;++i) {
            float s=((i-ax)*vy-(j-ay)*vx)/det, t=((j-ay)*ux-(i-ax)*uy)/det;
            if(s<-1e-5f||t<-1e-5f||s+t>1.00001f)continue;
            float weights[3]={(1-s-t)/a[2],s/b[2],t/c[2]};
            float z=1/(weights[0]+weights[1]+weights[2]);
            int index=j*w+i;
            if(z>=depth[index])continue;
            depth[index]=z;
            float u=0,v=0,x=0,y=0,nz=0;
            for(int l=0;l<3;l++){
                float p=weights[l]*z;
                u+=p*uv[2*f[l]]; v+=p*uv[2*f[l]+1];
                x+=p*normals[3*f[l]]; y+=p*normals[3*f[l]+1]; nz+=p*normals[3*f[l]+2];
            }
            u=std::clamp(u*tw-.5f,0.f,tw-1.001f);
            v=std::clamp((1-v)*th-.5f,0.f,th-1.001f);
            int p=int(v)*tw+int(u);
            u-=int(u);v-=int(v);
            auto out=rgba+4*index;
            for(int l=0;l<3;l++){
                auto row=tex+3*p+l;
                out[l]=((1-u)*row[0]+u*row[3])*(1-v)+((1-u)*row[tw*3]+u*row[tw*3+3])*v;
            }
            float rx=(i+.5f-w*.5f)/focal+.18f, ry=(j+.5f-h*.5f)/focal+.22f;
            out[3]=std::clamp(-(x*rx+y*ry+nz)/std::sqrt((rx*rx+ry*ry+1)*(x*x+y*y+nz*nz+1e-9f)),0.f,1.f);
        }
    }
}
