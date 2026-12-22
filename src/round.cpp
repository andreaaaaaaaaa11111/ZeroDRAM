// Offline part of the compressor: rounds a matrix with error feedback over its inputs and a trellis over its outputs.
#include "zerodram.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <thread>
#include <vector>
#include <arm_neon.h>
namespace {
constexpr int C=32,S=16; // columns of a panel, states
// The columns of a panel are visited in the order 0 4 8 .. 28 1 5 .. 31, as a circle. Integer y has the low bits
// Q=y&1 and P=y>>1&1, and P[i] = Q[i-1] ^ Q[i+2] ^ Q[i+3] is not free, so it costs no space. The best such integers
// are 1.06 dB closer to the real values than plain rounding at the same rate. The search is exhaustive: bit j of
// a state is Q[i+2-j], one lane per starting state, and a path must end in the state where it started.
struct Trellis{
    uint8_t label[S][2];uint16x8_t dec[C][S][2];
    Trellis(){for(int s=0;s<S;s++)for(int q=0;q<2;q++)label[s][q]=uint8_t(2*((s>>3^s^q)&1)+(s>>2&1));}
    void run(const float* t,int32_t* y){ // both in the order of the columns
        uint16_t e[C][4];int32_t v[C][4];
        for(int i=0;i<C;i++){const int c=4*(i%8)+i/8;for(int l=0;l<4;l++){const int32_t z=int32_t(std::lrint((t[c]-float(l))*.25f))*4+l;const float d=t[c]-float(z);v[i][l]=z;e[i][l]=uint16_t(d*d*1024.f+.5f);}}
        uint16x8_t m[2][S][2];alignas(16) uint16_t start[S][S];for(int s=0;s<S;s++)for(int j=0;j<S;j++)start[s][j]=s==j?0:60000;std::memcpy(m[0],start,sizeof start);
        for(int i=0;i<C;i++){auto &o=m[i&1],&w=m[~i&1];
            for(int s=0;s<S;s++){const int a=s>>1,b=a|S/2,q=s&1;const uint16x8_t ea=vdupq_n_u16(e[i][label[a][q]]),eb=vdupq_n_u16(e[i][label[b][q]]);
                for(int h=0;h<2;h++){const uint16x8_t x=vqaddq_u16(o[a][h],ea),z=vqaddq_u16(o[b][h],eb);w[s][h]=vminq_u16(x,z);dec[i][s][h]=vcgtq_u16(x,z);}}}
        uint16_t end[S][S];std::memcpy(end,m[C&1],sizeof end);int s=0;for(int j=1;j<S;j++)if(end[j][j]<end[s][s])s=j;
        const int lane=s;for(int i=C-1;i>=0;i--){const int q=s&1,p=(s>>1)|(reinterpret_cast<const uint16_t*>(dec[i][s])[lane]?S/2:0);y[4*(i%8)+i/8]=v[i][label[p][q]];s=p;}
    }
};
}
// W [k][n]: real weights; on return the values that were rounded, feedback from earlier inputs included. U [k][k]: upper factor
// of the inverse covariance of the inputs. V [n][n]: how the error of an output is felt by the outputs of later panels, or null.
// a, c: units of the inputs and outputs. q: integers, W ~ q*a*c.
extern "C" void zd_round(float* W,int k,int n,const float* U,const float* V,const float* a,const float* c,int threads,int16_t* q){
    constexpr int B=64;const int T=std::clamp(threads,1,n/C);std::vector<float> E(size_t(k)*size_t(n)); // errors of all rows
    struct alignas(128) Cell{std::atomic<int> rows{0};};std::vector<Cell> done(static_cast<size_t>(T));
    auto part=[&](int t,int lo,int hi){ // columns lo..hi. A row waits for the columns before it
        const int w=hi-lo;Trellis trellis;auto row=[&](int i){return W+size_t(i)*size_t(n)+lo;};auto err=[&](int i){return E.data()+size_t(i)*size_t(n)+lo;};
        std::vector<std::vector<float>> near;if(V)for(int p=lo;p<hi;p+=C){near.emplace_back(size_t(p)*C);for(int j=0;j<p;j++)std::memcpy(near.back().data()+size_t(j)*C,V+size_t(j)*size_t(n)+p,C*4);}
        for(int s=0;s<k;s+=B){
            const int e=std::min(k,s+B);
            for(int i=s;i<e;i++){
                if(V&&t)for(int spin=0;done[size_t(t-1)].rows.load(std::memory_order_acquire)<=i;)if(++spin>2000)std::this_thread::yield();
                float *x=row(i),*d=err(i);int16_t* o=q+size_t(i)*size_t(n)+lo;const float f=1.f/U[size_t(i)*size_t(k)+size_t(i)];
                for(int p=0;p<w;p+=C){
                    float g[C],r[C];int32_t y[C];for(int j=0;j<C;j++)g[j]=x[p+j];
                    if(V){const float *m=near[size_t(p/C)].data(),*z=E.data()+size_t(i)*size_t(n);float32x4_t v[8];for(int j=0;j<8;j++)v[j]=vld1q_f32(g+4*j);
                        for(int j=0;j<lo+p;j++,m+=C)for(int h=0;h<8;h++)v[h]=vfmaq_n_f32(v[h],vld1q_f32(m+4*h),z[j]);
                        for(int j=0;j<8;j++)vst1q_f32(g+4*j,v[j]);}
                    for(int j=0;j<C;j++)r[j]=g[j]/(a[i]*c[lo+p+j]);
                    trellis.run(r,y);for(int j=0;j<C;j++){o[p+j]=int16_t(y[j]);d[p+j]=x[p+j]-float(y[j])*(a[i]*c[lo+p+j]);}}
                done[size_t(t)].rows.store(i+1,std::memory_order_release);
                for(int l=i+1;l<e;l++){float* y=row(l);const float h=U[size_t(i)*size_t(k)+size_t(l)]*f;for(int j=0;j<w;j+=4)vst1q_f32(y+j,vfmsq_n_f32(vld1q_f32(y+j),vld1q_f32(d+j),h));}
            }
            for(int l=e;l<k;l++){float* y=row(l);
                for(int i=s;i<e;i+=4){float h[4];const float* d[4];for(int j=0;j<4;j++){h[j]=U[size_t(i+j)*size_t(k)+size_t(l)]/U[size_t(i+j)*size_t(k)+size_t(i+j)];d[j]=err(i+j);}
                    for(int j=0;j<w;j+=4){float32x4_t z=vld1q_f32(y+j);for(int b=0;b<4;b++)z=vfmsq_n_f32(z,vld1q_f32(d[b]+j),h[b]);vst1q_f32(y+j,z);}}}
        }};
    std::vector<std::thread> v;for(int t=1;t<T;t++)v.emplace_back(part,t,n/C*t/T*C,n/C*(t+1)/T*C);part(0,0,n/C/T*C);for(auto& t:v)t.join();
}
