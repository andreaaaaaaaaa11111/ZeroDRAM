// Offline part of the compressor: rounds a matrix to odd multiples of half a step with error feedback over the inputs,
// and gives every block of 4 inputs x 32 columns the width that is worth its bits.
#include "zerodram.h"
#include <algorithm>
#include <cmath>
#include <vector>
#include <arm_neon.h>
// W [k][n]: real weights, destroyed. U [k][k]: upper factor of the inverse input covariance. a, c: step of every input and
// output. A block of width b costs mu*(b+over), in squared steps. q: odd integers, or zeros in blocks of width 0.
extern "C" void zd_round(float* W,int k,int n,const float* U,const float* a,const float* c,float mu,float over,int top,int16_t* q,uint8_t* bits){
    constexpr int B=64,C=32;std::vector<float> E(size_t(B)*size_t(n)),ic(static_cast<size_t>(n));for(int j=0;j<n;j++)ic[size_t(j)]=1.f/c[j];
    const float32x4_t half=vdupq_n_f32(.5f);auto row=[&](auto* p,int i){return p+size_t(i)*size_t(n);};
    for(int s=0;s<k;s+=B){
        const int e=std::min(k,s+B);
        for(int g=s;g<e;g+=4){
            uint8_t* b=bits+size_t(g/4)*size_t(n/C);
            for(int p=0;p<n/C;p++){
                float v[4*C],best;float32x4_t peak=vdupq_n_f32(0),zero=peak;
                for(int i=0;i<4;i++){const float u=1.f/a[g+i];for(int j=0;j<C;j+=4){const float32x4_t x=vabsq_f32(vmulq_n_f32(vmulq_f32(vld1q_f32(row(W,g+i)+p*C+j),vld1q_f32(&ic[size_t(p*C+j)])),u));vst1q_f32(v+i*C+j,x);peak=vmaxq_f32(peak,x);zero=vfmaq_f32(zero,x,x);}}
                best=vaddvq_f32(zero);b[p]=0;int hi=1;while(hi<top&&vmaxvq_f32(peak)>float(1<<(hi-1)))hi++;
                for(int w=hi;w>=std::max(1,hi-3);w--){
                    const float32x4_t lim=vdupq_n_f32(float(1<<(w-1))-.5f);float32x4_t d=vdupq_n_f32(0);
                    for(int i=0;i<4*C;i+=4){const float32x4_t x=vld1q_f32(v+i),y=vsubq_f32(x,vminq_f32(vaddq_f32(vrndmq_f32(x),half),lim));d=vfmaq_f32(d,y,y);}
                    const float t=vaddvq_f32(d)+mu*(float(w)+over);if(t<best){best=t;b[p]=uint8_t(w);}
                }
            }
            for(int i=g;i<g+4;i++){
                float *w=row(W,i),*d=row(E.data(),i-s);int16_t* o=row(q,i);const float f=1.f/U[size_t(i)*size_t(k)+size_t(i)];
                for(int p=0;p<n/C;p++){
                    const int width=b[p];const float32x4_t lim=vdupq_n_f32(width?float(1<<(width-1))-.5f:0.f);
                    for(int j=p*C;j<p*C+C;j+=4){
                        const float32x4_t unit=vmulq_n_f32(vld1q_f32(c+j),a[i]),x=vld1q_f32(w+j),y=vmaxq_f32(vminq_f32(vaddq_f32(vrndmq_f32(vdivq_f32(x,unit)),half),lim),vnegq_f32(lim));
                        vst1_s16(o+j,vmovn_s32(vcvtq_s32_f32(vaddq_f32(y,y))));vst1q_f32(d+j,vmulq_n_f32(vfmsq_f32(x,y,unit),f));}
                }
                for(int l=i+1;l<e;l++){float* y=row(W,l);const float h=U[size_t(i)*size_t(k)+size_t(l)];for(int j=0;j<n;j+=4)vst1q_f32(y+j,vfmsq_n_f32(vld1q_f32(y+j),vld1q_f32(d+j),h));}
            }
        }
        for(int l=e;l<k;l++){float* y=row(W,l);
            for(int i=s;i<e;i+=4){const float *h=U+size_t(i)*size_t(k)+size_t(l),*d=row(E.data(),i-s);const float h0=h[0],h1=h[k],h2=h[2*size_t(k)],h3=h[3*size_t(k)];
                for(int j=0;j<n;j+=4){float32x4_t t=vld1q_f32(y+j);t=vfmsq_n_f32(t,vld1q_f32(d+j),h0);t=vfmsq_n_f32(t,vld1q_f32(row(d,1)+j),h1);t=vfmsq_n_f32(t,vld1q_f32(row(d,2)+j),h2);vst1q_f32(y+j,vfmsq_n_f32(t,vld1q_f32(row(d,3)+j),h3));}}}
    }
}
